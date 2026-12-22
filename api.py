import io
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel
from pypdf import PdfReader

import adaptive_rag

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MB cap to save space and free-tier quota

app = FastAPI(
    title="Adaptive RAG API",
    description="Backend API for Adaptive RAG Assistant",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$|^https://[a-zA-Z0-9-]+\.vercel\.app$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str


def refresh_pdf_list() -> list[str]:
    meta_rows = adaptive_rag.vector_store.get(include=["metadatas"]).get("metadatas") or []
    pdf_names = sorted({Path(m["source"]).name for m in meta_rows if m and m.get("source")})
    adaptive_rag.PDF_NAMES = pdf_names
    adaptive_rag.PDF_LIST_TEXT = ", ".join(pdf_names) if pdf_names else "your uploaded PDFs"
    return pdf_names


@app.get("/")
def home():
    return {"message": "Adaptive RAG API is running"}


@app.get("/health")
def health():
    return {"status": "healthy", "indexed_pdfs": adaptive_rag.PDF_NAMES}


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    safe_name = Path(file.filename).name
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(content) > MAX_FILE_BYTES:
        raise HTTPException(status_code=400, detail="File too large. Keep PDFs under 5 MB.")

    save_path = DATA_DIR / safe_name

    # Read and extract text before modifying data/ or ChromaDB
    try:
        reader = PdfReader(io.BytesIO(content))
        documents = []
        for page_index, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                documents.append(
                    Document(
                        page_content=text,
                        metadata={"source": str(save_path), "page": page_index},
                    )
                )
    except Exception as error:
        print("PDF READ ERROR:", repr(error), flush=True)
        raise HTTPException(status_code=400, detail="Could not read this PDF file.")

    if not documents:
        raise HTTPException(
            status_code=400,
            detail="No readable text found. This PDF may be scanned.",
        )

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise HTTPException(status_code=400, detail="No text chunks could be created.")

    # Index new chunks first, then remove old chunks with the same filename
    try:
        existing = adaptive_rag.vector_store.get(include=["metadatas"])
        old_ids = [
            doc_id
            for doc_id, meta in zip(existing.get("ids") or [], existing.get("metadatas") or [])
            if meta and Path(meta.get("source", "")).name == safe_name
        ]
        adaptive_rag.vector_store.add_documents(chunks)
        if old_ids:
            adaptive_rag.vector_store.delete(ids=old_ids)

        
        indexed_pdfs = refresh_pdf_list()
    except Exception as error:
        print("UPLOAD INDEX ERROR:", repr(error), flush=True)
        raise HTTPException(
            status_code=502,
            detail="Failed to index the PDF. Check the terminal.",
        )

    return {
        "status": "uploaded",
        "filename": safe_name,
        "pages": len(reader.pages),
        "chunks_added": len(chunks),
        "indexed_pdfs": indexed_pdfs,
    }

@app.delete("/pdfs/{filename}")
def delete_pdf(filename: str):
    if "/" in filename or "\\" in filename or filename in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    existing = adaptive_rag.vector_store.get(include=["metadatas"])
    old_ids = [
        doc_id
        for doc_id, meta in zip(existing.get("ids") or [], existing.get("metadatas") or [])
        if meta and Path(meta.get("source", "")).name == filename
    ]

    if not old_ids:
        raise HTTPException(status_code=404, detail=f"'{filename}' is not indexed.")

    adaptive_rag.vector_store.delete(ids=old_ids)
    indexed_pdfs = refresh_pdf_list()

    return {
        "status": "deleted",
        "filename": filename,
        "chunks_removed": len(old_ids),
        "indexed_pdfs": indexed_pdfs,
    }

@app.post("/ask")
def ask(request: AskRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Please enter a question.")

    initial_state = {
        "original_question": question,
        "question": question,
        "route": "",
        "source_type": "",
        "documents": [],
        "rewrite_count": 0,
        "generation": "",
        "grounding_status": "",
    }

    try:
        final_state = adaptive_rag.app.invoke(initial_state)
        sources = [
            {"source": doc["source"], "page": doc["page"]}
            for doc in final_state.get("documents", [])
        ]
        return {
            "question": question,
            "route": final_state.get("route", ""),
            "source_type": final_state.get("source_type", ""),
            "answer": final_state.get("generation", ""),
            "grounding_status": final_state.get("grounding_status", ""),
            "sources": sources,
        }
    except Exception as error:
        print("ADAPTIVE RAG ERROR:", repr(error), flush=True)
        raise HTTPException(
            status_code=502,
            detail="Adaptive RAG request failed. Check the terminal.",
        )