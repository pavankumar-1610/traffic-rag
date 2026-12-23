"""
Traffic Rules & Road Safety Assistant (RAG chatbot)
Run locally:  streamlit run app.py
"""

import os
import tempfile
from pathlib import Path

import streamlit as st

import rag

DATA_DIR = Path(__file__).parent / "data"
DEFAULT_MODEL = "gemini-3.8-flash"  # free tier on Google AI Studio
# Tried in order if the main model is busy (503) or out of free quota (429)
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-2.5-flash"]

st.set_page_config(page_title="Traffic Rules Assistant", page_icon="🚦", layout="wide")


# ---------- secrets / config ----------
def get_secret(name: str, default: str | None = None) -> str | None:
    try:
        return st.secrets[name]
    except Exception:
        return os.getenv(name, default)


GOOGLE_API_KEY = get_secret("GOOGLE_API_KEY")
GEMINI_MODEL = get_secret("GEMINI_MODEL", DEFAULT_MODEL)
# Gemini 3 models "think" before answering by default, which is slow.
# Looking up a fine in retrieved text needs little reasoning, so keep it low ("minimal" is not supported by gemini-3.8-flash).
THINKING_LEVEL = get_secret("GEMINI_THINKING_LEVEL", "low")


# ---------- cached heavy objects (built once per server) ----------
@st.cache_resource(show_spinner="Loading embedding model...")
def load_embeddings():
    return rag.get_embeddings()


@st.cache_resource(show_spinner="Reading traffic-law PDFs and building the index...")
def load_index(chunk_size: int, chunk_overlap: int):
    docs = rag.load_pdfs(DATA_DIR)
    if not docs:
        return None, 0, 0
    chunks = rag.split_docs(docs, chunk_size, chunk_overlap)
    return rag.build_index(chunks, load_embeddings()), len(docs), len(chunks)


def index_uploaded(files, chunk_size, chunk_overlap):
    with tempfile.TemporaryDirectory() as tmp:
        for f in files:
            (Path(tmp) / f.name).write_bytes(f.getvalue())
        docs = rag.load_pdfs(tmp)
        for d in docs:  # keep the original file name, not the temp path
            d.metadata["source"] = Path(d.metadata["source"]).name
    chunks = rag.split_docs(docs, chunk_size, chunk_overlap)
    return rag.build_index(chunks, load_embeddings()), len(docs), len(chunks)


# ---------- sidebar ----------
# Normal users see a clean app. Developer settings appear only when the address
# ends with ?dev=1 (e.g. for demos or comparing search methods). This hides the
# settings; it does not secure them.
DEV_MODE = st.query_params.get("dev") == "1"

# Defaults used by everyone (the values that tested best)
top_k, search_mode, use_rewrite = 6, "hybrid", True
chunk_size, chunk_overlap, temperature = 1000, 200, 0.1

with st.sidebar:
    if DEV_MODE:
        st.header("⚙️ Developer settings")
        top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, top_k)
        search_mode = st.radio(
            "Search method",
            list(rag.SEARCH_MODES),
            format_func=rag.SEARCH_MODES.get,
            help="Compare how each search finds chunks. Hybrid is what the app normally uses.",
        )
        use_rewrite = st.toggle("Fix spelling with AI before searching", value=use_rewrite,
                                help="Turn off when comparing search methods, so each one gets exactly your words.")
        chunk_size = st.select_slider("Chunk size (characters)", [500, 750, 1000, 1500], value=chunk_size)
        chunk_overlap = st.select_slider("Chunk overlap", [0, 100, 200, 300], value=chunk_overlap)
        temperature = st.slider("Temperature", 0.0, 1.0, temperature, 0.1)
        st.divider()

    st.subheader("📄 Documents")
    uploads = st.file_uploader("Optional: use your own PDFs instead", type="pdf", accept_multiple_files=True)

    if st.button("Clear chat"):
        st.session_state.messages = []

    if DEV_MODE:
        st.caption(f"LLM: `{GEMINI_MODEL}` (Google Gemini) · Search: {rag.SEARCH_MODES[search_mode]} · Embeddings: all-MiniLM-L6-v2")


# ---------- build / pick the index ----------
if uploads:
    key = (tuple(f.name for f in uploads), chunk_size, chunk_overlap)
    if st.session_state.get("upload_key") != key:
        with st.spinner("Indexing your PDFs..."):
            st.session_state.upload_index = index_uploaded(uploads, chunk_size, chunk_overlap)
            st.session_state.upload_key = key
    index, n_pages, n_chunks = st.session_state.upload_index
else:
    index, n_pages, n_chunks = load_index(chunk_size, chunk_overlap)

# ---------- main page ----------
st.title("🚦 Traffic Rules & Road Safety Assistant")
st.write(
    "Ask about Indian traffic law and penalties (Motor Vehicles Act 2019, Andhra Pradesh fines). "
    "Answers come only from the official documents, with page citations."
)

if not GOOGLE_API_KEY:
    st.error("GOOGLE_API_KEY is missing. Add it to `.streamlit/secrets.toml` (local) or the app's Secrets (Streamlit Cloud).")
    st.stop()
if index is None:
    st.warning("No PDFs found. Put the traffic-law PDFs in the `data/` folder, or upload some in the sidebar.")
    st.stop()

if DEV_MODE:
    st.caption(f"Indexed {n_pages} pages into {n_chunks} chunks.")

models = [GEMINI_MODEL] + [m for m in FALLBACK_MODELS if m != GEMINI_MODEL]
llms = [(m, rag.make_llm(m, GOOGLE_API_KEY, temperature, THINKING_LEVEL)) for m in models]
# Query rewriting is a tiny task: use the fastest model first, no creativity.
REWRITE_MODELS = ["gemini-3.5-flash-lite", GEMINI_MODEL]
rewrite_llms = [(m, rag.make_llm(m, GOOGLE_API_KEY, 0.0, "low")) for m in REWRITE_MODELS]

if "messages" not in st.session_state:
    st.session_state.messages = []

examples = [
    "What is the fine for riding without a helmet?",
    "What is the penalty for triple riding on a two-wheeler?",
    "What happens if I drive without a licence?",
    "What is the fine for drunk driving?",
    "What is the fine for using a mobile phone while driving?",
    "What is the penalty if a minor drives a vehicle?",
]
# Suggested questions live in the sidebar so they stay visible after every answer.
with st.sidebar:
    st.divider()
    st.subheader("💡 Try a question")
    for i, q in enumerate(examples):
        if st.button(q, key=f"example_{i}", width="stretch"):
            st.session_state.pending = q


def _chain(first, rest):
    if first:
        yield first
    yield from rest


def show_sources(hits, rewritten=None, mode="hybrid"):
    label = f"📚 Sources ({len(hits)} chunks · {rag.SEARCH_MODES.get(mode, mode)})" if DEV_MODE else "📚 Sources"
    with st.expander(label):
        if rewritten and DEV_MODE:
            st.caption(f"🔎 Searched as: {rewritten}")
        for doc, score in hits:
            if DEV_MODE:
                st.markdown(f"**{rag.source_label(doc)}** · chunk {doc.metadata.get('chunk_id')} · score {score:.4f}")
            else:
                st.markdown(f"**{rag.source_label(doc)}**")
            st.text(doc.page_content[:800] + ("..." if len(doc.page_content) > 800 else ""))
            st.divider()


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("hits"):
            show_sources(m["hits"], m.get("rewritten"), m.get("mode", "hybrid"))

question = st.chat_input("Ask a traffic-rules question...") or st.session_state.pop("pending", None)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        rewritten = None
        if use_rewrite:
            with st.spinner("Understanding your question..."):
                rewritten = rag.rewrite_query(rewrite_llms, question)  # fixes typos, adds legal terms
        hits = rag.retrieve(index, question, k=top_k, rewritten=rewritten, mode=search_mode)  # milliseconds
        try:
            # stream the answer so words appear as soon as Gemini produces them
            used = {}
            with st.spinner("Thinking..."):
                stream = rag.stream_with_fallback(
                    llms, question, [d for d, _ in hits], on_switch=lambda m: used.update(model=m)
                )
                first = next(stream, "")  # wait (with spinner) until a model starts answering
            reply = st.write_stream(_chain(first, stream))
            if used.get("model") and used["model"] != GEMINI_MODEL:
                st.caption(f"Answered by fallback model `{used['model']}` ({GEMINI_MODEL} was busy).")
        except Exception as e:  # all models failed: bad key, no network, quota used up
            reply = f"⚠️ Gemini is not available right now. Please try again in a minute.\n\nDetails: `{e}`"
            st.markdown(reply)
        show_sources(hits, rewritten, search_mode)
    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "hits": hits, "rewritten": rewritten, "mode": search_mode}
    )
