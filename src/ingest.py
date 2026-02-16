"""
Document ingestion: load PDFs and chunk for RAG.

- Load single PDF or all PDFs in a directory.
- Chunk with RecursiveCharacterTextSplitter (preserves metadata for citations).
"""

from pathlib import Path
from typing import List, Union

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Default chunking: 1000 chars, 200 overlap (per implementation guide)
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200


def load_pdfs(path: Union[str, Path]) -> List[Document]:
    """
    Load PDF(s) from a file or directory.

    - If `path` is a file: load that PDF.
    - If `path` is a directory: load all .pdf files under it (non-recursive for
      DirectoryLoader with glob "*.pdf", or recursive with "**/*.pdf").

    Preserves metadata from loaders: typically "source" (file path) and "page".
    """
    path = Path(path).resolve()
    if not path.exists():
        return []

    if path.is_file():
        if path.suffix.lower() != ".pdf":
            return []
        loader = PyPDFLoader(str(path))
        return loader.load()

    # Directory: load all PDFs
    loader = DirectoryLoader(
        str(path),
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,
    )
    return loader.load()


def chunk_documents(
    documents: List[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Document]:
    """
    Split documents into overlapping chunks.

    Metadata (e.g. source, page) is preserved on each chunk for citations.
    """
    if not documents:
        return []

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return text_splitter.split_documents(documents)


def ingest(
    path: Union[str, Path],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Document]:
    """
    Load PDFs from `path` (file or directory) and return chunked documents.

    Each chunk keeps metadata (source, page) for later citation.
    """
    raw = load_pdfs(path)
    return chunk_documents(raw, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
