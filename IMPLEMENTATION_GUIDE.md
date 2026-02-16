# RAG Chatbot — Implementation Guide

This guide walks you through building a **Retrieval-Augmented Generation (RAG)** system for domain knowledge using LangChain, vector stores (FAISS / Pinecone), and Hugging Face models.

---

## 1. Overview

**RAG** combines:
1. **Retrieval** — Embed your documents, store vectors, and fetch relevant chunks for each query.
2. **Augmentation** — Inject those chunks into the LLM context.
3. **Generation** — The LLM answers using your data instead of only its training.

**Pipeline:** Documents → Load & Chunk → Embed → Vector DB → Query → Retrieve → LLM → Answer.

---

## 2. Recommended Path

| Phase | Vector DB | LLM / Embeddings | Use case |
|-------|-----------|-------------------|----------|
| **Dev / local** | FAISS (local file) | Hugging Face (embeddings + optional local LLM) | Fast iteration, no API keys |
| **Staging / prod** | Pinecone | Hugging Face or OpenAI | Scale, persistence, metadata filter |

**Suggested order:**
1. Implement the full pipeline with **FAISS** and **Hugging Face** locally.
2. Add **Pinecone** as an alternative vector store behind a single interface.
3. Optionally add **OpenAI** (or another API) for the LLM if you need higher quality or lower latency.

---

## 3. Environment Setup

### 3.1 Python & virtual environment

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### 3.2 Dependencies

Install core packages (see `requirements.txt`):

- **LangChain** — orchestration, document loaders, chains
- **LangChain Community** — Hugging Face, FAISS, Pinecone integrations
- **Hugging Face** — `sentence-transformers` (embeddings), optional `transformers` (local LLM)
- **FAISS** — via `faiss-cpu` (or `faiss-gpu` if you have CUDA)
- **Pinecone** — `pinecone-client` (when you add cloud vector store)
- **PDF** — `pypdf` or `unstructured` for PDF parsing

### 3.3 Environment variables

Create `.env` from `.env.example`:

- `HUGGINGFACEHUB_API_TOKEN` — for Hugging Face Hub models (if used).
- `PINECONE_API_KEY`, `PINECONE_ENVIRONMENT`, `PINECONE_INDEX` — when you enable Pinecone.
- Optional: `OPENAI_API_KEY` if you add OpenAI as LLM/embeddings later.

---

## 4. Document Ingestion

### 4.1 Load PDFs

Use LangChain document loaders:

```python
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader, UnstructuredPDFLoader

# Single file
loader = PyPDFLoader("path/to/doc.pdf")

# Entire directory (e.g. data/pdfs/)
loader = DirectoryLoader("data/pdfs", glob="**/*.pdf", loader_cls=PyPDFLoader)

documents = loader.load()
```

For complex layouts/tables, consider `UnstructuredPDFLoader` (requires `unstructured` and system dependencies).

### 4.2 Chunking strategy

Avoid naive fixed-size chunking; it can break sentences and tables.

- **Recursive character splitter** (good default):

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    separators=["\n\n", "\n", ". ", " ", ""]
)
chunks = text_splitter.split_documents(documents)
```

- **Tune:** `chunk_size` (e.g. 500–1500), `chunk_overlap` (e.g. 100–200). Larger chunks = more context but fewer, coarser retrievals.
- **Advanced:** Semantic or hierarchical chunking, or table-aware splitting if your PDFs are table-heavy.

---

## 5. Embeddings

### 5.1 Hugging Face embeddings (local)

Use `sentence-transformers` via LangChain:

```python
from langchain_community.embeddings import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",  # 384 dims, fast
    model_kwargs={"device": "cpu"}  # or "cuda"
)
```

Popular options:
- `sentence-transformers/all-MiniLM-L6-v2` — 384 dims, fast, good for many domains.
- `sentence-transformers/all-mpnet-base-v2` — 768 dims, higher quality, slower.
- Domain-specific models from Hugging Face if your topic is specialized.

### 5.2 Embedding your chunks

```python
# Done implicitly when you create the vector store (see below)
# Or explicitly:
# vectors = embeddings.embed_documents([c.page_content for c in chunks])
```

---

## 6. Vector Store

### 6.1 FAISS (local development)

- No API keys, runs on your machine, good for iteration.
- Persist to a file so you don’t re-embed every run.

```python
from langchain_community.vectorstores import FAISS

vectorstore = FAISS.from_documents(
    documents=chunks,
    embedding=embeddings
)
vectorstore.save_local("vector_store_faiss")
```

Load later:

```python
vectorstore = FAISS.load_local("vector_store_faiss", embeddings, allow_dangerous_deserialization=True)
```

### 6.2 Pinecone (staging / production)

- Create an index in Pinecone (same dimension as your embedding model, e.g. 384 for MiniLM).
- Metric: `cosine` for similarity.

```python
from langchain_community.vectorstores import Pinecone
import pinecone

pinecone.init(api_key=os.getenv("PINECONE_API_KEY"), environment=os.getenv("PINECONE_ENVIRONMENT"))
index = pinecone.Index(os.getenv("PINECONE_INDEX"))

vectorstore = Pinecone.from_documents(
    documents=chunks,
    embedding=embeddings,
    index_name=os.getenv("PINECONE_INDEX")
)
```

Use a single “vector store” abstraction in your code (e.g. factory or config) so you can switch between FAISS and Pinecone.

---

## 7. Retrieval

- **Similarity search:** `vectorstore.similarity_search(query, k=4)`.
- **With scores:** `vectorstore.similarity_search_with_score(query, k=4)`.
- **Metadata filter:** If you store metadata (e.g. `source`, `section`), filter in the store when supported (Pinecone supports it; FAISS has limited support).

Use a **retriever** so LangChain can plug it into a chain:

```python
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})
```

---

## 8. LLM and RAG Chain

### 8.1 Hugging Face Hub (API)

Requires `HUGGINGFACEHUB_API_TOKEN`:

```python
from langchain_community.llms import HuggingFaceHub

llm = HuggingFaceHub(
    repo_id="google/flan-t5-large",
    model_kwargs={"temperature": 0.2, "max_length": 512}
)
```

### 8.2 Local Hugging Face pipeline

No API key; runs on your machine:

```python
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline

pipe = pipeline("text2text-generation", model="google/flan-t5-base", max_length=512)
llm = HuggingFacePipeline(pipeline=pipe)
```

### 8.3 RAG chain (retrieve + generate)

```python
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="Use only the following context to answer the question. If the answer is not in the context, say so.\n\nContext:\n{context}\n\nQuestion: {question}\n\nAnswer:"
)

qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True,
    chain_type_kwargs={"prompt": prompt}
)

response = qa.invoke({"query": "What is X according to the documents?"})
print(response["result"])
print(response["source_documents"])
```

Use **return_source_documents=True** so you can show citations and debug retrieval.

---

## 9. Putting It Together (High-Level Flow)

1. **Ingest:** Load PDFs from a folder (e.g. `data/pdfs/`).
2. **Chunk:** Split with `RecursiveCharacterTextSplitter`.
3. **Embed & store:** Create FAISS (or Pinecone) from chunks + Hugging Face embeddings.
4. **Persist:** FAISS: `save_local`; Pinecone: data is already in the cloud.
5. **Serve:** On each user query, run the RAG chain (retriever + LLM) and return answer + optional sources.

Implement two entry points:
- **Script 1:** Ingest documents → build/update vector store (run when docs change).
- **Script 2 (or app):** Load vector store → create retriever → run RAG chain for each query (CLI or simple web API).

---

## 10. Production Considerations

- **Chunking:** Prefer semantic or structured chunking for tables and long sections.
- **Embedding drift:** Re-embed when you change chunking or model; version your index.
- **Observability:** Log queries, retrieved doc IDs, and response times; add simple metrics.
- **Cost:** Limit context size and token usage; consider reranking (e.g. Cohere Rerank) to use fewer, better chunks.
- **Safety:** Don’t expose internal docs via prompt; validate/sanitize user input and model output.

---

## 11. File Layout Suggestion

```
RAG-Chatbot/
├── .env
├── .env.example
├── requirements.txt
├── README.md
├── IMPLEMENTATION_GUIDE.md   # this file
├── TODO.md
├── ARCHITECTURE.md
├── data/
│   └── pdfs/                 # your PDFs here
├── vector_store_faiss/       # FAISS index (gitignore)
├── src/
│   ├── __init__.py
│   ├── config.py             # env, paths, model names
│   ├── ingest.py             # load PDFs, chunk, embed, save vector store
│   ├── vector_store.py       # FAISS + Pinecone factory
│   └── chain.py              # retriever + LLM + RAG chain
├── scripts/
│   ├── run_ingest.py         # run ingestion
│   └── run_chat.py           # interactive or API query
└── tests/
    └── ...
```

Use this with the **TODO.md** checklist to implement step by step.
