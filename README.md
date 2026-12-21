# 🚦 Traffic Rules & Road Safety Assistant

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about Indian traffic law and penalties, such as *"What is the fine for triple riding in Andhra Pradesh?"*. Every answer is grounded in official documents and shows the page it came from.

**Live demo:** _add your Streamlit link here_ · **Screenshots:** _add 1–2 images here_

## Why
Traffic fines changed a lot with the Motor Vehicles (Amendment) Act 2019, and the official PDFs are long and hard to search. This assistant finds the right section and explains it in plain language, with citations so you can check it.

It pairs with my YOLOv8 traffic-monitoring project: **the vision model detects the violation, this assistant explains the rule and the penalty.**

## How it works

```
INDEXING (once, at startup)
PDFs ──► PyPDFLoader (page by page) ──► RecursiveCharacterTextSplitter
         (chunk 1000 chars, overlap 200) ──► all-MiniLM-L6-v2 embeddings (384-dim)
         ──► FAISS vector index

QUESTION (every time)
Question ──► embed ──► FAISS similarity search (top-k = 4)
         ──► prompt = rules + retrieved chunks + question
         ──► Google Gemini (gemini-3.8-flash) ──► answer + page citations
```

The prompt tells the model to answer **only** from the retrieved context and to say "I don't know" otherwise. This reduces hallucinated fine amounts.

## Tech stack (all free)
| Part | Tool |
|---|---|
| LLM | Google Gemini API, `gemini-3.8-flash` (free tier, configurable) |
| Embeddings | HuggingFace `sentence-transformers/all-MiniLM-L6-v2` (local, CPU) |
| Vector store | FAISS |
| Orchestration | LangChain |
| PDF parsing | pypdf |
| UI + hosting | Streamlit, Streamlit Community Cloud |

## Features
- Chat with history, example questions
- Sources expander: file, page, chunk id and distance score for every retrieved chunk
- Sidebar controls for top-k, chunk size, overlap and temperature (to show how they change answers)
- Upload your own PDFs to try it on other documents

## Project structure
```
app.py                      Streamlit UI
rag.py                      RAG pipeline: load, split, embed, retrieve, answer
data/                       source PDFs
requirements.txt
.streamlit/secrets.toml.example
```

## Run locally
```bash
python -m venv venv
venv\Scripts\activate            # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
copy .streamlit\secrets.toml.example .streamlit\secrets.toml   # then paste your Gemini key
streamlit run app.py
```

## Evaluation
Tested on _N_ real questions. _Fill in after testing:_

| # | Question | Result (correct / partial / wrong) | Note |
|---|---|---|---|
| 1 | Fine for riding without a helmet? | | |

## Limitations and next steps
- Scanned (image-only) PDFs and complex tables don't extract well; OCR would help.
- Laws and state fines change; answers are only as current as the PDFs.
- Gemini free tier has daily request limits.
- Ideas: hybrid keyword + semantic search (BM25 + FAISS), a re-ranker, metadata filters by state, automatic evaluation with a labelled question set.

_Not legal advice. Always check the official notification._
