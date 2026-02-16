# Environment Variables

Copy `.env.example` to `.env` and set only the variables you need. Do not commit `.env`.

---

## Where to put PDFs

Place all PDFs you want to ingest in:

- **`data/pdfs/`** (default)

Override the directory with:

- **`RAG_PDFS_DIR`** — absolute or relative path to the folder containing `.pdf` files.

Run `python scripts/run_ingest.py` after adding or changing files there.

---

## RAG (paths and models)

All of these are **optional**; defaults work for local FAISS + Hugging Face.

| Variable | Description | Default |
|----------|-------------|---------|
| **RAG_PDFS_DIR** | Directory from which to load PDFs | `data/pdfs/` (relative to project root) |
| **RAG_FAISS_INDEX** | Directory where the FAISS vector index is saved/loaded | `vector_store_faiss/` |
| **RAG_EMBEDDING_MODEL** | Hugging Face sentence-transformers model for embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384 dims) |
| **RAG_EMBEDDING_DEVICE** | Device for embedding (and LLM) inference | `cpu` (use `cuda` if you have a GPU) |
| **RAG_LLM_MODEL** | Local LLM used for answering (e.g. FLAN-T5) | `google/flan-t5-base` |
| **RAG_RETRIEVER_K** | Number of document chunks retrieved per query | `4` |

---

## Pinecone (only when using Pinecone as vector store)

Required when you switch the vector backend to Pinecone (Phase 5). Create an index with **dimension = 384** (for `all-MiniLM-L6-v2`) and **metric = cosine**.

| Variable | Description |
|----------|-------------|
| **PINECONE_API_KEY** | Your Pinecone API key |
| **PINECONE_ENVIRONMENT** | Pinecone environment (e.g. `us-east-1-aws`) |
| **PINECONE_INDEX** | Name of the Pinecone index |

---

## Hugging Face Hub

Only needed if you use a **Hugging Face Hub**-based LLM (e.g. via API) instead of the local pipeline.

| Variable | Description |
|----------|-------------|
| **HUGGINGFACEHUB_API_TOKEN** | Token from [Hugging Face → Settings → Access Tokens](https://huggingface.co/settings/tokens). Also used for higher rate limits when downloading models. |

---

## OpenAI (optional, for future use)

If you add OpenAI as the LLM or for embeddings:

| Variable | Description |
|----------|-------------|
| **OPENAI_API_KEY** | Your OpenAI API key |

---

## Summary

- **Local default:** No env vars required; set `.env` only if you want overrides.
- **PDFs:** Use `data/pdfs/` or set `RAG_PDFS_DIR`.
- **Pinecone / Hub / OpenAI:** See tables above and `.env.example`.
