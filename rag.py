"""
RAG pipeline for the Traffic Rules & Road Safety Assistant.

Kept separate from the Streamlit UI so each step is easy to explain:
    1. load_pdfs      -> read PDFs page by page (keeps page numbers)
    2. split_docs     -> cut pages into overlapping chunks
    3. build_index    -> embed chunks and store the vectors in FAISS
    4. retrieve       -> embed the question, find the top-k closest chunks
    5. answer         -> put the chunks + question in a prompt, ask the LLM
"""

import re
import time
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

SYSTEM_PROMPT = """You are a helpful assistant for Indian traffic rules and road safety.
Answer ONLY using the context below. Each context block starts with its source in [square brackets].
Rules:
- If the answer is not in the context, say: "I don't know based on the documents I have."
- Do not invent fine amounts, section numbers or rules.
- Mention the section number and fine amount when the context has them.
- The Motor Vehicles (Amendment) Act 2019 changes the old Act by substitution, e.g.
  'In section 185 ... for the words "which may extend to two thousand rupees", the words "of ten thousand rupees" shall be substituted'.
  This means the NEW penalty under section 185 is ten thousand rupees. Read such text this way and state the new amount.
- Common names: drunk driving = section 185, helmet = 194D, triple riding = 194C, no licence = 181,
  mobile phone while driving = 184, juvenile/minor driving = 199A, over-speeding = 183.
- Cite the sources you used at the end, like: (Source: MV_Act_2019.pdf, page 12).
- Keep the answer short and clear.

Context:
{context}"""

PROMPT = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), ("human", "{question}")]
)


def load_pdfs(folder: str | Path) -> list[Document]:
    """Load every PDF in a folder. Each page becomes one Document with
    metadata {'source': file path, 'page': 0-based page number}."""
    docs: list[Document] = []
    for pdf in sorted(Path(folder).glob("*.pdf")):
        docs.extend(PyPDFLoader(str(pdf)).load())
    return docs


def split_docs(docs: list[Document], chunk_size: int = 1000, chunk_overlap: int = 200) -> list[Document]:
    """Split pages into overlapping chunks. Overlap keeps a sentence that
    falls on a chunk boundary readable in at least one chunk."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = i
    return chunks


def get_embeddings():
    """Free local embedding model (384-dim vectors, runs on CPU)."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},  # cosine similarity
    )


# ---------- hybrid retrieval: keyword (BM25) + semantic (FAISS) ----------
# Laws use formal words ("influence of alcohol", "pillion rider", "protective
# headgear") while people say "drunk driving", "triple riding", "helmet".
# Three simple fixes work together:
#   1. a small glossary adds the legal terms to the user's question
#   2. BM25 keyword search finds exact section numbers and legal words
#   3. FAISS semantic search finds chunks with similar meaning
# The two ranked lists are merged with Reciprocal Rank Fusion (RRF).

QUERY_GLOSSARY = {
    ("drunk", "drink", "alcohol", "liquor", "intoxicated", "185"):
        "driving by a drunken person under the influence of alcohol or drugs breath analyser section 185 ten thousand rupees",
    ("triple", "three people", "3 people", "pillion", "extra rider", "194c"):
        "motor cycle carrying more than one person in addition to the driver pillion rider section 128 section 194C",
    ("helmet", "headgear", "194d"):
        "protective headgear helmet motor cycle section 129 section 194D",
    ("licence", "license", "dl ", "181"):
        "driving without licence section 3 section 181 five thousand rupees",
    ("phone", "mobile", "cell", "calling", "texting", "184"):
        "use of handheld communications devices while driving section 184 dangerous driving",
    ("minor", "juvenile", "underage", "under 18", "child driving", "199a"):
        "offences by juveniles guardian or owner deemed guilty section 199A",
    ("speed", "overspeed", "speeding", "183"):
        "driving at excessive speed section 183",
    ("seat belt", "seatbelt", "194b"):
        "safety belt section 194B",
    ("insurance", "uninsured", "196"):
        "driving uninsured vehicle section 196",
    ("red light", "signal", "jumping"):
        "jumping a red light dangerous driving section 184",
    ("overload", "excess load", "weight", "weighing"):
        "driving vehicle exceeding permissible weight excess load tonne section 194",
}
# Section numbers are triggers too, so "section 194D" also finds the helmet rule
# (not just the many lists that only mention "194D").


def _fuzzy_words(text: str) -> set[str]:
    """Words in the question plus glossary words they are close to,
    so typos like 'helmat' or 'drnk' still match 'helmet' / 'drunk'."""
    import difflib

    vocab = {w for words in QUERY_GLOSSARY for w in words if " " not in w.strip()}
    found = set()
    for tok in re.findall(r"[a-z]+", text.lower()):
        found.add(tok)
        found.update(difflib.get_close_matches(tok, vocab, n=1, cutoff=0.75))
    return found


def expand_query(question: str) -> str:
    q = f" {question.lower()} "
    fuzzy = _fuzzy_words(question)
    extra = [
        legal for words, legal in QUERY_GLOSSARY.items()
        if any(w in q for w in words) or any(w.strip() in fuzzy for w in words)
    ]
    return question + (" " + " ".join(extra) if extra else "")


# ---------- query rewriting with the LLM ----------
REWRITE_PROMPT = """Rewrite the user's question about Indian traffic law for a document search.
- Fix spelling mistakes and expand short forms.
- Add the formal legal words and section number if you know them
  (e.g. drunk driving -> driving under the influence of alcohol, section 185).
- Output ONE line only: the corrected question followed by the legal keywords. No explanation.

Question: {question}"""


def rewrite_query(llms: list[tuple[str, object]], question: str) -> str:
    """Ask a fast model to fix typos and add legal terms. If every model fails,
    return the original question so search still works."""
    prompt = REWRITE_PROMPT.format(question=question)
    for _, llm in llms:
        try:
            text = llm.invoke(prompt).text.strip().splitlines()[0].strip()
            if text:
                return text[:400]
        except Exception:
            continue
    return question


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class HybridIndex:
    def __init__(self, chunks: list[Document], embeddings):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.faiss = FAISS.from_documents(chunks, embeddings)
        self.bm25 = BM25Okapi([_tokens(c.page_content) for c in chunks])

    def search(self, question: str, k: int = 6, rrf_k: int = 60, rewritten: str | None = None,
               mode: str = "hybrid", expand: bool = True, neighbours: bool = True) -> list[tuple[Document, float]]:
        """mode: "hybrid" (BM25 + FAISS), "faiss" (meaning only) or "bm25" (words only).
        expand / neighbours can be switched off to measure what they add (see eval/)."""
        text = question if not rewritten or rewritten == question else f"{question} {rewritten}"
        # search with the original words + the LLM rewrite (if any) + glossary terms
        query = expand_query(text) if expand else text
        pool = max(k * 3, 20)  # look deeper in each list before merging

        semantic, keyword = [], []
        if mode not in ("hybrid", "faiss", "bm25"):
            raise ValueError(f"Unknown search mode {mode!r}")
        if mode in ("hybrid", "faiss"):
            semantic = [d for d, _ in self.faiss.similarity_search_with_score(query, k=pool)]
        if mode in ("hybrid", "bm25"):
            bm25_scores = self.bm25.get_scores(_tokens(query))
            keyword = [self.chunks[i] for i in sorted(range(len(self.chunks)), key=lambda i: -bm25_scores[i])[:pool]]

        # Reciprocal Rank Fusion: score = sum over lists of 1 / (rrf_k + rank)
        fused: dict[int, float] = {}
        for ranked in (semantic, keyword):
            for rank, d in enumerate(ranked):
                cid = d.metadata["chunk_id"]
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)

        # Always keep the top keyword hits (exact legal words / section numbers),
        # then fill the remaining places by fused score.
        must = [d.metadata["chunk_id"] for d in keyword[: (k + 1) // 2]] if mode == "hybrid" else []
        rest = [c for c in sorted(fused, key=fused.get, reverse=True) if c not in must]
        best = (must + rest)[:k]
        best.sort(key=fused.get, reverse=True)
        get = self._with_next if neighbours else (lambda c: self.chunks[c])
        return [(get(c), fused[c]) for c in best]

    def _with_next(self, cid: int) -> Document:
        """Return the chunk joined with the chunk after it (same file).
        Laws often split one rule across a chunk boundary, e.g. 'In section 185 ...'
        in one chunk and the new fine amounts in the next."""
        doc = self.chunks[cid]
        nxt = self.chunks[cid + 1] if cid + 1 < len(self.chunks) else None
        if nxt is None or nxt.metadata.get("source") != doc.metadata.get("source"):
            return doc
        return Document(page_content=doc.page_content + "\n" + nxt.page_content, metadata=doc.metadata)


def build_index(chunks: list[Document], embeddings) -> HybridIndex:
    return HybridIndex(chunks, embeddings)


SEARCH_MODES = {
    "hybrid": "Hybrid: FAISS + BM25 (recommended)",
    "faiss": "FAISS only (meaning)",
    "bm25": "BM25 only (keywords)",
}


def retrieve(index: HybridIndex, question: str, k: int = 6, rewritten: str | None = None,
             mode: str = "hybrid") -> list[tuple[Document, float]]:
    """Return the top-k chunks with their rank-fusion score (higher = more relevant)."""
    if mode not in SEARCH_MODES:
        raise ValueError(f"Unknown search mode {mode!r}; use one of {list(SEARCH_MODES)}")
    return index.search(question, k=k, rewritten=rewritten, mode=mode)


def source_label(doc: Document) -> str:
    name = Path(doc.metadata.get("source", "unknown")).name
    page = doc.metadata.get("page")
    page_txt = f", page {page + 1}" if isinstance(page, int) else ""
    return f"{name}{page_txt}"


def format_context(docs: list[Document]) -> str:
    return "\n\n---\n\n".join(f"[{source_label(d)}]\n{d.page_content}" for d in docs)


def answer(llm, question: str, docs: list[Document]) -> str:
    messages = PROMPT.format_messages(context=format_context(docs), question=question)
    return llm.invoke(messages).text  # .text joins Gemini's content blocks into one string


def stream_answer(llm, question: str, docs: list[Document]):
    """Same as answer(), but yields the reply piece by piece so the UI can
    show words as soon as the model produces them."""
    messages = PROMPT.format_messages(context=format_context(docs), question=question)
    for chunk in llm.stream(messages):
        if chunk.text:
            yield chunk.text


# ---------- LLM with retry + fallback (for a reliable live demo) ----------
# Free-tier Gemini sometimes answers 503 "high demand" or 429 "quota".
# Strategy: retry the same model briefly, then fall back to the next model.
RETRYABLE = ("503", "UNAVAILABLE", "overloaded", "high demand", "429", "RESOURCE_EXHAUSTED", "500", "INTERNAL", "timed out", "Timeout")


def make_llm(model: str, api_key: str, temperature: float, thinking_level: str = "low"):
    from langchain_google_genai import ChatGoogleGenerativeAI

    kwargs = dict(model=model, api_key=api_key, temperature=temperature, max_retries=1, timeout=30)
    if model.startswith("gemini-2"):
        kwargs["thinking_budget"] = 0  # Gemini 2.x uses a token budget, 0 = no thinking
    else:
        kwargs["thinking_config"] = {"thinking_level": thinking_level}
    return ChatGoogleGenerativeAI(**kwargs)


def _is_retryable(err: Exception) -> bool:
    msg = str(err)
    return any(code in msg for code in RETRYABLE)


def stream_with_fallback(llms: list[tuple[str, object]], question: str, docs: list[Document],
                         tries_per_model: int = 2, on_switch=None):
    """Yield the answer from the first model that works.
    llms: [(model_name, llm), ...] in order of preference.
    on_switch(model_name) is called when a model starts answering (used by the UI)."""
    messages = PROMPT.format_messages(context=format_context(docs), question=question)
    last_err = None
    for name, llm in llms:
        for attempt in range(tries_per_model):
            stream = llm.stream(messages)
            try:
                first = next(stream)  # errors (503/429) show up here, before any text is shown
            except StopIteration:
                return
            except Exception as e:
                last_err = e
                if not _is_retryable(e):
                    break  # e.g. bad key or unsupported setting: try the next model
                time.sleep(1.5 * (attempt + 1))  # short backoff
                continue
            if on_switch:
                on_switch(name)
            if first.text:
                yield first.text
            for chunk in stream:
                if chunk.text:
                    yield chunk.text
            return
    raise RuntimeError(f"All models failed. Last error: {last_err}")
