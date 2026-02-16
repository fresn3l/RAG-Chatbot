#!/usr/bin/env python3
"""
Load PDFs from data/pdfs/, chunk, embed, and save to FAISS.

Run from project root: python scripts/run_ingest.py
"""

import sys
from pathlib import Path

# Project root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from src.config import FAISS_INDEX_PATH, PDFS_DIR
from src.ingest import ingest
from src.vector_store import build_and_save_faiss


def main():
    if not PDFS_DIR.is_dir():
        print(f"PDFs directory not found: {PDFS_DIR}")
        print("Create it and add PDF files, or set RAG_PDFS_DIR.")
        sys.exit(1)

    print(f"Loading PDFs from: {PDFS_DIR}")
    chunks = ingest(PDFS_DIR)

    if not chunks:
        print("No documents produced. Add at least one .pdf file to the directory.")
        sys.exit(1)

    print(f"Chunked into {len(chunks)} segments.")
    sample = chunks[0]
    meta = getattr(sample, "metadata", {}) or {}
    print(f"Sample metadata: source={meta.get('source', 'N/A')}, page={meta.get('page', 'N/A')}")

    print("Building embeddings and FAISS index...")
    build_and_save_faiss(chunks, index_path=FAISS_INDEX_PATH)
    print(f"Saved vector store to {FAISS_INDEX_PATH}")


if __name__ == "__main__":
    main()
