"""
RAG chain: retriever + prompt + LLM for question-answering over documents.
"""

from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import PromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableSequence

from src.config import RAG_LLM_MODEL, RETRIEVER_K
from src.llm import get_llm as _get_llm

# Prompt instructs the model to answer only from the provided context.
RAG_PROMPT_TEMPLATE = """Use only the following context to answer the question. If the answer is not in the context, say "I don't know" or "Not found in the documents."

Context:
{context}

Question: {input}

Answer:"""


def build_rag_chain(
    retriever: BaseRetriever,
    llm,
    prompt_template: str = RAG_PROMPT_TEMPLATE,
) -> RunnableSequence:
    """
    Build a RAG chain: retrieve docs → stuff into prompt → LLM → answer.

    - retriever: e.g. vector_store.as_retriever(search_kwargs={"k": 4})
    - llm: any LangChain LLM (e.g. HuggingFacePipeline)
    - Returns a runnable that accepts {"input": question} and returns
      {"answer": str, "context": [Document], "input": str}.
    """
    prompt = PromptTemplate(
        input_variables=["context", "input"],
        template=prompt_template,
    )
    stuff_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, stuff_chain)


def get_retriever(vector_store, k: int = RETRIEVER_K):
    """Return a retriever from the vector store with top-k similarity search."""
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )


def get_llm(model_name: str = RAG_LLM_MODEL, max_length: int = 512):
    """Return a local LLM for the RAG chain (no API key required)."""
    return _get_llm(model_name=model_name, max_length=max_length)
