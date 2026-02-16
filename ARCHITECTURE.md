# RAG Chatbot — Architecture

High-level design for the retrieval-augmented generation system.

---

## System Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         RAG CHATBOT SYSTEM                               │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   INGESTION (offline / on doc update)                                    │
│   ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────────────┐  │
│   │  PDFs    │───▶│  Chunk   │───▶│  Embed   │───▶│  Vector Store    │  │
│   │ (data/)  │    │ (splitter)│    │ (HF)     │    │ (FAISS/Pinecone) │  │
│   └──────────┘    └──────────┘    └──────────┘    └──────────────────┘  │
│                                                                         │
│   QUERY (online)                                                        │
│   ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────────────┐  │
│   │  Query   │───▶│ Retrieve │───▶│ Augment  │───▶│  LLM (HF/OpenAI) │  │
│   │ (user)   │    │ (vector)  │    │ (prompt)  │    │  → Answer        │  │
│   └──────────┘    └──────────┘    └──────────┘    └──────────────────┘  │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Components

| Component | Responsibility | Tech choices |
|-----------|----------------|--------------|
| **Document loader** | Load PDFs (and optionally other formats) from disk | LangChain `PyPDFLoader`, `DirectoryLoader` |
| **Chunker** | Split documents into overlapping segments | `RecursiveCharacterTextSplitter` |
| **Embedder** | Turn text into vectors | Hugging Face `sentence-transformers` via LangChain |
| **Vector store** | Store and search vectors by similarity | FAISS (local), Pinecone (cloud) |
| **Retriever** | Given a query, return top-k relevant chunks | LangChain retriever interface |
| **LLM** | Generate answer from query + retrieved context | Hugging Face Hub / pipeline, or OpenAI |
| **RAG chain** | Wire retriever + prompt + LLM into one call | LangChain `RetrievalQA` |

---

## Data Flow

### Ingestion

1. Read PDFs from a configured directory.
2. Extract text and optional metadata (source, page).
3. Split into chunks with overlap.
4. Embed each chunk with the chosen embedding model.
5. Write vectors (and metadata) to the vector store; persist (FAISS to disk, Pinecone to cloud).

### Query

1. User sends a natural-language question.
2. Query is embedded with the same embedding model.
3. Vector store returns the top-k most similar chunks.
4. Chunks are inserted into a prompt template as “context”.
5. LLM generates an answer conditioned on context + question.
6. Optionally return source documents for citations.

---

## Design Decisions

- **FAISS first, Pinecone later:** Reduces setup and cost during development; same retriever interface so switching is a config change.
- **Hugging Face for embeddings:** Free, local-friendly, and good quality with models like `all-MiniLM-L6-v2` or `all-mpnet-base-v2`.
- **Single RAG chain:** Start with one retriever + one LLM; you can add reranking or multi-step flows later.
- **Separate ingest vs query:** Ingestion runs on doc updates; the chat path only loads the vector store and runs the chain.

---

## Security & Operations

- **Secrets:** Keep API keys and tokens in `.env`; never commit them.
- **Input:** Validate/sanitize user queries to avoid prompt injection or abuse.
- **Output:** Consider filtering or flagging model output before showing to users.
- **Observability:** Log queries, retrieval results, and latency to debug and tune.

---

## Possible Extensions

- **Reranker:** Add a second model to rerank top-N retrievals before sending to the LLM.
- **Hybrid search:** Combine vector similarity with keyword (e.g. BM25) for better recall.
- **Conversation memory:** Keep chat history and optionally include it in the prompt or retrieval.
- **Multi-index:** Separate vector stores or namespaces per domain or tenant.
