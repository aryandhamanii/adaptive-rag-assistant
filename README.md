# Adaptive RAG Assistant

An Adaptive Retrieval-Augmented Generation (RAG) web app with an interactive Three.js 3D interface. It automatically routes each question between your uploaded PDFs (stored in ChromaDB) and live web search (Wikipedia Action API + filtered `ddgs` fallback), verifies answer grounding, and shows sources on flippable 3D cards.

## How It Works

The LangGraph workflow in `adaptive_rag.py` runs these stages on every query:

1. **Route (`route_question`)**: Uses Gemini (`gemini-3.5-flash-lite`) to choose between `vectorstore` (if PDFs are indexed and relevant) and `web_search`.
2. **Retrieve (`retrieve`)**: Searches ChromaDB (`k=4`) using `gemini-embedding-2` (768 dimensions).
3. **Grade (`grade_documents`)**: Scores all retrieved PDF chunks in a single batched LLM call and keeps only relevant ones.
4. **Rewrite / Fallback (`rewrite_query` -> `web_search`)**: If no PDF chunk is relevant, rewrites the query once and retries ChromaDB before falling back to web search.
5. **Web Search (`web_search`)**: Queries the official Wikipedia Action API first (no API key required) and adds filtered results from enabled `ddgs` backends (`startpage`, `grokipedia`, `brave`, `duckduckgo`, `mojeek`, and `yahoo` last with `/aclick` ad links stripped).
6. **Generate & Verify (`generate` -> `check_grounding`)**: Answers strictly from the retrieved context with citations, then checks whether the response is grounded and addresses the question.

## Tech Stack

- **Backend & Workflow:** Python, LangGraph, FastAPI, Pydantic, `python-dotenv`
- **LLM & Embeddings:** Google Gemini (`gemini-3.5-flash-lite`, `gemini-embedding-2`) via `langchain-google-genai`
- **Vector Store:** ChromaDB (`chroma_db/`) via `langchain-chroma`
- **Search:** Wikipedia Action API + `ddgs`
- **Frontend:** Single-file `frontend/index.html` using Three.js (`0.187.0` via jsDelivr CDN) with a pure-CSS 3D fallback
- **Deployment:** Render (backend) and Vercel (frontend)

## Project Highlights

- **Unified 3D Routing Scene:** PDF page cluster, router prism, and web globe animated inside a single shared WebGL canvas (with drag-to-rotate controls).
- **Flip Cards for Verification:** Flip any answer card (`↻ Sources`) to inspect the grounding check and clickable source links, or hit `▶ 3D` to replay the route animation inline.
- **PDF Library Tray:** Upload `.pdf` files (up to 5 MB), track indexed documents, and delete entries from ChromaDB directly in the UI.

## API Endpoints

The frontend connects to `https://adaptive-rag-assistant-60me.onrender.com`:

- `GET /health` — Returns service status and `indexed_pdfs`.
- `POST /upload` — Indexes an uploaded `.pdf` (max 5 MB) into ChromaDB and returns page/chunk counts.
- `POST /ask` — Accepts `{"question": "..."}` and returns `answer`, `source_type`, `route`, `sources`, and `grounding_status`.
- `DELETE /pdfs/{filename}` — Removes a document's chunks from ChromaDB.

## Local Setup

1. Clone the repository:
   ```bash
   git clone [https://github.com/aryandhamanii/adaptive-rag-assistant.git](https://github.com/aryandhamanii/adaptive-rag-assistant.git)
   cd adaptive-rag-assistant
   ```

2. Create a `.env` file in the project root with your Gemini API key:
   ```text
   GOOGLE_API_KEY=your_gemini_api_key
   ```
   (`GEMINI_API_KEY` is also accepted.)

3. Install the Python dependencies (`langgraph`, `langchain-chroma`, `langchain-google-genai`, `ddgs`, `python-dotenv`, `pydantic`, plus FastAPI/Uvicorn and PDF loading packages used by your API server).

4. Test the LangGraph workflow directly in the terminal:
   ```bash
   python adaptive_rag.py
   ```

## Deployment Notes

- On Render's free tier, the backend may spin down after inactivity, so the first request can take around a minute to wake up.
- Because local disk storage is ephemeral on free-tier redeploys, `chroma_db/` resets whenever the backend restarts or redeploys; re-upload PDFs after a redeploy.
- Shared cloud IPs can occasionally trigger rate limits on `ddgs` scrapers, while the Wikipedia Action API provides consistent factual coverage without an API key.