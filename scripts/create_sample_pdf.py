#!/usr/bin/env python3
"""Generate a minimal sample PDF in data/pdfs/ for testing the RAG pipeline."""

import os
import sys

# Add project root so we can resolve data/pdfs/
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

OUTPUT_DIR = os.path.join(ROOT, "data", "pdfs")
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "sample.pdf")

# Content that will be retrievable when testing RAG
SAMPLE_CONTENT = """
RAG Chatbot Sample Document

This is a sample PDF for testing the retrieval-augmented generation pipeline.
The RAG system embeds documents into a vector store and uses an LLM to answer
queries grounded in this data.

Key concepts:
- Retrieval: find relevant text chunks using semantic similarity.
- Augmentation: add those chunks to the LLM context.
- Generation: the model produces an answer based on the provided context.

Place your own domain PDFs in this folder and run the ingest script to index them.
"""


def main():
    try:
        from fpdf import FPDF
    except ImportError:
        print("Install fpdf2 to generate the sample PDF: pip install fpdf2")
        sys.exit(1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(180, 8, SAMPLE_CONTENT.strip())
    pdf.output(OUTPUT_PATH)

    print(f"Created {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
