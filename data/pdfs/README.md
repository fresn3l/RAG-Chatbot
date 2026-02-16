# PDF documents for RAG

Place your domain-knowledge PDF files in this folder. The ingestion pipeline will load all PDFs from here, chunk them, embed, and store in the vector database.

- **Sample PDF:** Run `python scripts/create_sample_pdf.py` from the project root to generate `sample.pdf` for testing.
- **Your own PDFs:** Add any `.pdf` files; they will be included on the next ingest run.
