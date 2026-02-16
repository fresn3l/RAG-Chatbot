#!/usr/bin/env python3
"""
Interactive RAG chatbot: load FAISS, run retrieval + LLM, print answer and sources.

Run from project root: python scripts/run_chat.py
Ensure you have run scripts/run_ingest.py first so vector_store_faiss/ exists.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from src.chain import build_rag_chain, get_llm, get_retriever
from src.vector_store import load_faiss


def main():
    print("Loading vector store and model...")
    vector_store = load_faiss()
    retriever = get_retriever(vector_store)
    llm = get_llm()
    chain = build_rag_chain(retriever, llm)
    print("Ready. Ask a question (or 'quit' / 'exit' to stop).\n")

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            print("Bye.")
            break

        result = chain.invoke({"input": query})
        answer = result.get("answer", "").strip()
        sources = result.get("context", [])

        print("\nAnswer:", answer or "(no answer)")
        if sources:
            print("\nSources:")
            for i, doc in enumerate(sources[:3], 1):
                meta = getattr(doc, "metadata", {}) or {}
                source = meta.get("source", "N/A")
                page = meta.get("page", "?")
                snippet = (doc.page_content or "")[:200].replace("\n", " ")
                if len((doc.page_content or "")) > 200:
                    snippet += "..."
                print(f"  {i}. {source} (page {page}): {snippet}")
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
