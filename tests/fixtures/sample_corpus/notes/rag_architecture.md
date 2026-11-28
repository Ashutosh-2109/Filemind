# Retrieval-Augmented Generation (RAG) Architecture Notes

Retrieval-Augmented Generation combines a retriever over external local knowledge bases with a language model generator.

## Pipeline Stages
1. Ingestion and document parsing (PDF, DOCX, Markdown, plain text).
2. Chunking documents into overlapping semantic windows with page provenance.
3. Indexing chunks into both lexical (BM25 / SQLite FTS5) and dense vector stores (FAISS).
4. Hybrid retrieval using Reciprocal Rank Fusion (RRF) and optional cross-encoder reranking.
5. Grounded answer synthesis with strict citations back to source files.
