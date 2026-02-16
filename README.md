# RAG-Based Chatbot for Domain Knowledge

A **retrieval-augmented generation (RAG)** system that embeds your documents (e.g. PDFs), stores them in a vector database, and uses an LLM to answer questions grounded in that data.

**Tech stack:** LangChain, FAISS / Pinecone (vectors), Hugging Face (embeddings + local LLM).

---

## Quick start

1. **Set up the environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   cp .env.example .env        # optional: only if you need API keys or overrides
   ```

2. **Add your documents**  
   Place PDF files in **`data/pdfs/`**. (Run `python scripts/create_sample_pdf.py` to generate a sample PDF for testing.)

3. **Ingest** (build the vector index from your PDFs)
   ```bash
   python scripts/run_ingest.py
   ```

4. **Chat** (ask questions over your documents)
   ```bash
   python scripts/run_chat.py
   ```
   Type a question and press Enter; use `quit` or `exit` to stop.

No API keys are required for the default setup: embeddings and the LLM (FLAN-T5) run locally.

---

## Environment variables

Defaults work for local FAISS + Hugging Face. Override only when needed.

| Variable | Purpose | Default |
|----------|---------|---------|
| `RAG_PDFS_DIR` | Directory containing PDFs to ingest | `data/pdfs/` |
| `RAG_FAISS_INDEX` | Directory where the FAISS index is saved | `vector_store_faiss/` |
| `RAG_EMBEDDING_MODEL` | Sentence-transformers model for embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| `RAG_EMBEDDING_DEVICE` | Device for embeddings (and LLM) | `cpu` |
| `RAG_LLM_MODEL` | Local LLM for answers (e.g. FLAN-T5) | `google/flan-t5-base` |
| `RAG_RETRIEVER_K` | Number of document chunks retrieved per query | `4` |

For **Pinecone**, **Hugging Face Hub**, or **OpenAI**, see **[ENV.md](ENV.md)**.

---

## Docs in this repo

| Document | Purpose |
|----------|---------|
| **[ENV.md](ENV.md)** | All environment variables (RAG, Pinecone, Hugging Face, OpenAI). |
| **[IMPLEMENTATION_GUIDE.md](IMPLEMENTATION_GUIDE.md)** | Step-by-step implementation: ingestion, chunking, embeddings, vector store, RAG chain. |
| **[TODO.md](TODO.md)** | To-do list (Phases 1–6) and final phases plan. |
| **[ARCHITECTURE.md](ARCHITECTURE.md)** | High-level design, data flow, and components. |

---

## Recommended path

1. **Run with FAISS + Hugging Face** — No API keys; everything runs locally.
2. **Add your PDFs** to `data/pdfs/` and re-run **ingest** when you add or change documents.
3. **Add Pinecone** when you need cloud scale — see [TODO.md](TODO.md) Phase 5 and [IMPLEMENTATION_GUIDE.md](IMPLEMENTATION_GUIDE.md).
4. **Optionally use OpenAI** (or another API) for the LLM in production.

See [IMPLEMENTATION_GUIDE.md](IMPLEMENTATION_GUIDE.md) for detailed steps and code patterns.
