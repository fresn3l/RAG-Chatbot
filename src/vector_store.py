"""
Vector store: Hugging Face embeddings and FAISS index (build, save, load).
"""

from pathlib import Path
from typing import List

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from src.config import EMBEDDING_DEVICE, EMBEDDING_MODEL_NAME, FAISS_INDEX_PATH


def get_embeddings(
    model_name: str = EMBEDDING_MODEL_NAME,
    device: str = EMBEDDING_DEVICE,
) -> HuggingFaceEmbeddings:
    """Create Hugging Face embeddings (sentence-transformers)."""
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
    )


def build_and_save_faiss(
    documents: List[Document],
    index_path: Path | str = FAISS_INDEX_PATH,
    embeddings: HuggingFaceEmbeddings | None = None,
) -> FAISS:
    """
    Build FAISS index from documents, save to disk, and return the vector store.

    Run this after ingestion when PDFs change. Uses Hugging Face embeddings.
    """
    if not documents:
        raise ValueError("No documents to embed.")
    if embeddings is None:
        embeddings = get_embeddings()
    index_path = Path(index_path)
    index_path.mkdir(parents=True, exist_ok=True)

    vectorstore = FAISS.from_documents(
        documents=documents,
        embedding=embeddings,
    )
    vectorstore.save_local(str(index_path))
    return vectorstore


def load_faiss(
    index_path: Path | str = FAISS_INDEX_PATH,
    embeddings: HuggingFaceEmbeddings | None = None,
) -> VectorStore:
    """
    Load existing FAISS index from disk.

    Use this for query/chat so you don't re-embed every time.
    """
    index_path = Path(index_path)
    if not index_path.exists():
        raise FileNotFoundError(
            f"FAISS index not found at {index_path}. Run scripts/run_ingest.py first."
        )
    if embeddings is None:
        embeddings = get_embeddings()
    return FAISS.load_local(
        str(index_path),
        embeddings,
        allow_dangerous_deserialization=True,
    )
