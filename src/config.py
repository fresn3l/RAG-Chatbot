"""
Configuration: paths, embedding model, and env-based overrides.
"""

import os
from pathlib import Path

# Project root (directory containing src/)
ROOT = Path(__file__).resolve().parent.parent

# PDFs directory for ingestion
PDFS_DIR = Path(os.environ.get("RAG_PDFS_DIR", ROOT / "data" / "pdfs"))

# FAISS index directory (persisted to disk)
FAISS_INDEX_PATH = Path(os.environ.get("RAG_FAISS_INDEX", ROOT / "vector_store_faiss"))

# Hugging Face embedding model (sentence-transformers)
# all-MiniLM-L6-v2: 384 dims, fast. all-mpnet-base-v2: 768 dims, higher quality.
EMBEDDING_MODEL_NAME = os.environ.get("RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Device for embeddings: "cpu" or "cuda"
EMBEDDING_DEVICE = os.environ.get("RAG_EMBEDDING_DEVICE", "cpu")
