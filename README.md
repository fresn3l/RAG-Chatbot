# RAG-Based Chatbot for Domain Knowledge

A **retrieval-augmented generation (RAG)** system that embeds your documents (e.g. PDFs), stores them in a vector database, and uses an LLM to answer questions grounded in that data.

**Tech stack:** LangChain, FAISS / Pinecone (vectors), Hugging Face (embeddings + optional LLM).

---

## What’s in this repo

| Document | Purpose |
|----------|---------|
| **[IMPLEMENTATION_GUIDE.md](IMPLEMENTATION_GUIDE.md)** | Step-by-step implementation: ingestion, chunking, embeddings, vector store, RAG chain. |
| **[TODO.md](TODO.md)** | Prioritized to-do list (foundation → ingestion → FAISS → RAG → Pinecone → polish). |
| **[ARCHITECTURE.md](ARCHITECTURE.md)** | High-level design, data flow, and component overview. |

---

## Quick start (after implementation)

1. **Environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   cp .env.example .env   # edit with your API keys if needed
   ```

2. **Add documents**  
   Place PDFs in `data/pdfs/`.

3. **Ingest** (build vector index)
   ```bash
   python scripts/run_ingest.py
   ```

4. **Chat** (query the RAG)
   ```bash
   python scripts/run_chat.py
   ```

---

## Recommended path

1. **Start with FAISS + Hugging Face** — No API keys required for embeddings; run everything locally.
2. **Implement the full pipeline** — Follow [IMPLEMENTATION_GUIDE.md](IMPLEMENTATION_GUIDE.md) and [TODO.md](TODO.md).
3. **Add Pinecone when you need scale** — Same retriever interface; switch via config.
4. **Optionally add OpenAI** — For higher-quality or faster LLM responses in production.

See [IMPLEMENTATION_GUIDE.md](IMPLEMENTATION_GUIDE.md) for detailed steps and code patterns.
