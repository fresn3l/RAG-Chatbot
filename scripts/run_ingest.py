#!/usr/bin/env python3
"""
Load PDFs from data/pdfs/, chunk them, and pass to the next phase (embed + vector store).

Phase 2: only load + chunk; Phase 3 will add embedding and FAISS persistence.
Run from project root: python scripts/run_ingest.py
"""

import os
import sys

# Project root
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# Load env so config works when we add it
from dotenv import load_dotenv
load_dotenv(os.path.join(ROOT, ".env"))

from src.ingest import ingest

DEFAULT_PDFS_DIR = os.path.join(ROOT, "data", "pdfs")


def main():
    pdfs_dir = os.environ.get("RAG_PDFS_DIR", DEFAULT_PDFS_DIR)

    if not os.path.isdir(pdfs_dir):
        print(f"PDFs directory not found: {pdfs_dir}")
        print("Create it and add PDF files, or set RAG_PDFS_DIR.")
        sys.exit(1)

    print(f"Loading PDFs from: {pdfs_dir}")
    chunks = ingest(pdfs_dir)

    if not chunks:
        print("No documents produced. Add at least one .pdf file to the directory.")
        sys.exit(1)

    print(f"Chunked into {len(chunks)} segments (ready for Phase 3: embed + vector store).")
    # Show sample metadata for citations
    sample = chunks[0]
    meta = getattr(sample, "metadata", {}) or {}
    print(f"Sample chunk metadata: source={meta.get('source', 'N/A')}, page={meta.get('page', 'N/A')}")

    # Return chunks for use by Phase 3 (embed + save FAISS)
    return chunks


if __name__ == "__main__":
    main()
