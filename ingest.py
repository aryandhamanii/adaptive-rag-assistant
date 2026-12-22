import os
import shutil
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load your API key from .env
load_dotenv()
if not os.getenv("GOOGLE_API_KEY") and not os.getenv("GEMINI_API_KEY"):
    raise ValueError(
        "Missing API key. Check your .env file for GOOGLE_API_KEY or GEMINI_API_KEY."
    )

DATA_DIR = Path("data")
CHROMA_DIR = Path("chroma_db")


def main():
    # 2. Find all PDF files inside data/
    pdf_files = list(DATA_DIR.glob("*.pdf"))
    if not pdf_files:
        print("No PDFs found in the 'data' folder. Add a PDF and run again.")
        return

    print(f"Found {len(pdf_files)} PDF(s). Loading...")
    documents = []
    for pdf_path in pdf_files:
        loader = PyPDFLoader(str(pdf_path))
        documents.extend(loader.load())

    print(f"Loaded {len(documents)} page(s).")

    # 3. Split pages into overlapping chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        print("No readable text found. This PDF may be scanned.")
        return

    print(f"Split into {len(chunks)} chunk(s).")

    # 4. Set up Gemini embeddings (current stable model on the free tier)
    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2",
        output_dimensionality=768,
    )

    # 5. Clear old index so re-running doesn't duplicate chunks
    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)

    print("Creating embeddings and saving to ChromaDB...")
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

    print(f"Done! Saved {len(chunks)} chunk(s) into '{CHROMA_DIR}/'.")


if __name__ == "__main__":
    main()