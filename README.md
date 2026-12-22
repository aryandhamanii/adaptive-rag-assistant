# Adaptive RAG Assistant (Local, Free Tier)

A local PDF-to-Web Adaptive RAG assistant built with LangGraph, FastAPI, ChromaDB, DuckDuckGo search (`ddgs`), and Google Gemini (free tier). It routes questions between your indexed PDFs and live web search, grades retrieved chunks, rewrites weak queries once, falls back to the web if PDFs miss the topic, and checks grounding before answering.

## Project Layout

- `adaptive_rag.py` — LangGraph workflow (router, ChromaDB retriever, batch grader, query rewriter, DuckDuckGo web search, generator, grounding check) and optional CLI chat mode
- `api.py` — FastAPI backend (`/health`, `/ask`, `/upload`, `DELETE /pdfs/{filename}`)
- `ingest.py` — Initial PDF indexer for files inside `data/`
- `frontend/index.html` — Lightweight browser UI (single file, no Node/`node_modules`)
- `chroma_db/` — Local vector store
- `.env` — Holds `GOOGLE_API_KEY` or `GEMINI_API_KEY` (keep private; add `.env`, `.venv/`, and `chroma_db/` to `.gitignore` if pushing to Git)

## Requirements & Free-Tier Rules

- Run on an AI Studio project **without billing enabled** so hitting Gemini free-tier limits pauses requests instead of charging anything.
- Models used: `gemini-3.5-flash-lite` (generation & routing/grading) and `gemini-embedding-2` (768-dim embeddings).
- Uploaded PDFs are capped at **5 MB** to save disk space and quota. Raw copies of browser-uploaded PDFs are **not** saved into `data/`; only their text chunks and embeddings are stored in `chroma_db/`.

## How to Run

Open **two** PowerShell terminals inside `D:\adaptive-rag-assistant` and activate the virtual environment in each:

```powershell
.venv\Scripts\Activate.ps1