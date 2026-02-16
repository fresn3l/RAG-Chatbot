# RAG Chatbot — To-Do List

Prioritized checklist for building the RAG-based domain-knowledge chatbot. Tick items as you complete them.

---

## Phase 1: Foundation

- [ ] **1.1** Set up Python virtual environment (e.g. `python -m venv .venv`).
- [ ] **1.2** Create `requirements.txt` with: `langchain`, `langchain-community`, `sentence-transformers`, `faiss-cpu`, `pypdf`, `python-dotenv` (and optionally `pinecone-client`, `unstructured`).
- [ ] **1.3** Create `.env.example` with placeholders: `HUGGINGFACEHUB_API_TOKEN`, `PINECONE_API_KEY`, `PINECONE_ENVIRONMENT`, `PINECONE_INDEX`.
- [ ] **1.4** Add `.env` and `vector_store_faiss/` to `.gitignore`.
- [ ] **1.5** Create `data/pdfs/` and add at least one sample PDF for testing.

---

## Phase 2: Document Ingestion

- [ ] **2.1** Implement PDF loading (single file + directory) using `PyPDFLoader` or `DirectoryLoader`.
- [ ] **2.2** Add chunking with `RecursiveCharacterTextSplitter` (e.g. 1000 chars, 200 overlap).
- [ ] **2.3** (Optional) Add metadata (e.g. source path, page number) to chunks for citations.
- [ ] **2.4** Write a small `scripts/run_ingest.py` that loads PDFs from `data/pdfs/`, chunks, and passes to the next phase.

---

## Phase 3: Embeddings & Vector Store (FAISS)

- [ ] **3.1** Create a config module (e.g. `src/config.py`) for embedding model name, paths, and env vars.
- [ ] **3.2** Instantiate Hugging Face embeddings (e.g. `sentence-transformers/all-MiniLM-L6-v2`).
- [ ] **3.3** Build FAISS index from chunks and save to `vector_store_faiss/`.
- [ ] **3.4** Add logic to load existing FAISS index from disk (so you don’t re-embed every run).
- [ ] **3.5** Integrate ingestion script end-to-end: load PDFs → chunk → embed → save FAISS.

---

## Phase 4: Retrieval & RAG Chain

- [ ] **4.1** Create a retriever from the FAISS vector store (`as_retriever`, `k=4` or similar).
- [ ] **4.2** Choose LLM: Hugging Face Hub (e.g. `google/flan-t5-large`) or local pipeline (e.g. `HuggingFacePipeline` with `flan-t5-base`).
- [ ] **4.3** Build a RAG chain (e.g. `RetrievalQA`) with a prompt that instructs the model to use only the provided context.
- [ ] **4.4** Implement `scripts/run_chat.py`: load FAISS + retriever + chain, then loop on user input and print answer + optional source docs.
- [ ] **4.5** Test with several queries and verify answers are grounded in your PDFs.

---

## Phase 5: Pinecone (Optional / Production)

- [ ] **5.1** Sign up for Pinecone and create an index (dimension = embedding size, metric = cosine).
- [ ] **5.2** Add Pinecone credentials to `.env`.
- [ ] **5.3** Implement a vector store factory or switch in `src/vector_store.py`: FAISS vs Pinecone.
- [ ] **5.4** Run ingestion to populate Pinecone index.
- [ ] **5.5** Update `run_chat.py` to use configurable vector store (FAISS or Pinecone).

---

## Phase 6: Polish & Documentation

- [ ] **6.1** Add a short README: project goal, setup, how to run ingest and chat.
- [ ] **6.2** Document required env vars and where to put PDFs.
- [ ] **6.3** (Optional) Add a simple FastAPI or Streamlit UI for the chatbot.
- [ ] **6.4** (Optional) Add minimal tests (e.g. load one PDF, chunk, embed, one retrieval + chain run).

---

## Quick Reference: Suggested Order

1. Do **Phase 1** and **Phase 2** so you have chunks from PDFs.
2. Do **Phase 3** to get FAISS and persistence.
3. Do **Phase 4** to get end-to-end Q&A.
4. Add **Phase 5** when you need cloud scale or multi-user.
5. Use **Phase 6** to onboard others and harden the project.

Use **IMPLEMENTATION_GUIDE.md** for code-level details and **ARCHITECTURE.md** for high-level design.
