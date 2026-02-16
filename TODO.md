# RAG Chatbot — To-Do List

Prioritized checklist for building the RAG-based domain-knowledge chatbot. Tick items as you complete them.

**Status:** Phases 1–4 done (foundation, ingestion, FAISS, RAG chat). Remaining: Phase 5 (Pinecone, optional) and Phase 6 (polish & docs).

---

## Phase 1: Foundation

- [x] **1.1** Set up Python virtual environment (e.g. `python -m venv .venv`).
- [x] **1.2** Create `requirements.txt` with: `langchain`, `langchain-community`, `sentence-transformers`, `faiss-cpu`, `pypdf`, `python-dotenv` (and optionally `pinecone-client`, `unstructured`).
- [x] **1.3** Create `.env.example` with placeholders: `HUGGINGFACEHUB_API_TOKEN`, `PINECONE_API_KEY`, `PINECONE_ENVIRONMENT`, `PINECONE_INDEX`.
- [x] **1.4** Add `.env` and `vector_store_faiss/` to `.gitignore`.
- [x] **1.5** Create `data/pdfs/` and add at least one sample PDF for testing.

---

## Phase 2: Document Ingestion

- [x] **2.1** Implement PDF loading (single file + directory) using `PyPDFLoader` or `DirectoryLoader`.
- [x] **2.2** Add chunking with `RecursiveCharacterTextSplitter` (e.g. 1000 chars, 200 overlap).
- [x] **2.3** (Optional) Add metadata (e.g. source path, page number) to chunks for citations.
- [x] **2.4** Write a small `scripts/run_ingest.py` that loads PDFs from `data/pdfs/`, chunks, and passes to the next phase.

---

## Phase 3: Embeddings & Vector Store (FAISS)

- [x] **3.1** Create a config module (e.g. `src/config.py`) for embedding model name, paths, and env vars.
- [x] **3.2** Instantiate Hugging Face embeddings (e.g. `sentence-transformers/all-MiniLM-L6-v2`).
- [x] **3.3** Build FAISS index from chunks and save to `vector_store_faiss/`.
- [x] **3.4** Add logic to load existing FAISS index from disk (so you don’t re-embed every run).
- [x] **3.5** Integrate ingestion script end-to-end: load PDFs → chunk → embed → save FAISS.

---

## Phase 4: Retrieval & RAG Chain

- [x] **4.1** Create a retriever from the FAISS vector store (`as_retriever`, `k=4` or similar).
- [x] **4.2** Choose LLM: Hugging Face Hub (e.g. `google/flan-t5-large`) or local pipeline (e.g. `HuggingFacePipeline` with `flan-t5-base`).
- [x] **4.3** Build a RAG chain (e.g. `RetrievalQA`) with a prompt that instructs the model to use only the provided context.
- [x] **4.4** Implement `scripts/run_chat.py`: load FAISS + retriever + chain, then loop on user input and print answer + optional source docs.
- [x] **4.5** Test with several queries and verify answers are grounded in your PDFs.

---

## Phase 5: Pinecone (Optional / Production)

- [ ] **5.1** Sign up for Pinecone; create an index (dimension = 384 for all-MiniLM-L6-v2, metric = cosine).
- [ ] **5.2** Add `pinecone-client` to requirements; ensure PINECONE_* in `.env.example` are documented.
- [ ] **5.3** In `src/vector_store.py`: add `build_and_save_pinecone(documents, ...)` and `load_pinecone()`; add factory `get_vector_store(backend="faiss"|"pinecone")` or use env `RAG_VECTOR_BACKEND`.
- [ ] **5.4** In `scripts/run_ingest.py`: when backend is Pinecone, call build/save for Pinecone instead of (or in addition to) FAISS.
- [ ] **5.5** In `scripts/run_chat.py` and `src/chain.py` (retriever): load vector store from configurable backend (FAISS or Pinecone).

---

## Phase 6: Polish & Documentation

- [x] **6.1** README: ensure project goal, setup (venv, pip install, .env), and “run ingest → run chat” are clear; link to IMPLEMENTATION_GUIDE and TODO.
- [x] **6.2** Document all env vars (RAG_*, PINECONE_*, HUGGINGFACEHUB_*) in README or a short ENV.md; state where to put PDFs (`data/pdfs/`).
- [ ] **6.3** (Optional) Add a simple web UI: Streamlit (single script) or FastAPI + minimal HTML form for “ask a question” and display answer + sources.
- [ ] **6.4** (Optional) Add minimal tests: pytest for `ingest()` (one PDF → chunks), `load_faiss` + one `similarity_search`, and one `chain.invoke` (mock or small model).

---

## Final Phases: Implementation Plan

| Priority | Phase   | Goal | When to do it |
|----------|---------|------|----------------|
| **1**    | **6.1–6.2** | README + env/docs so others can run the project | Do first so repo is self-explanatory. |
| **2**    | **6.3** | Streamlit or FastAPI UI | When you want a browser interface instead of CLI. |
| **3**    | **6.4** | Minimal tests | When you want CI or safe refactors. |
| **4**    | **Phase 5** | Pinecone backend | When you need cloud scale, multi-user, or no local FAISS file. |

**Suggested order for “finals”:**

1. **Polish docs (6.1, 6.2)** — README and env/docs.
2. **Optional UI (6.3)** — Streamlit is fastest; FastAPI if you prefer REST.
3. **Optional tests (6.4)** — At least one test for ingest and one for RAG chain.
4. **Optional Pinecone (Phase 5)** — Only if you need a cloud vector DB.

Use **IMPLEMENTATION_GUIDE.md** for code-level details and **ARCHITECTURE.md** for high-level design.
