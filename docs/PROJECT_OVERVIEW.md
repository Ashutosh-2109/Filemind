# Project Overview — Filemind

## 1. Problem Statement

Personal knowledge accumulates across years of academic notes, PDFs, codebases, presentations, spreadsheets, and downloaded references. At a scale of **~400 GB** on Windows, traditional filename search fails when:

- The exact filename is forgotten (*"Find the document where I studied RAG architecture"*).
- Concepts are described using synonyms rather than literal keywords (*"Find documents discussing embeddings, even if the word embeddings is not in the filename"*).
- Duplicate or near-duplicate drafts exist under different filenames across nested folders.
- Documents need to be explored by semantic topic, compared side by side, or opened directly to relevant sections.

Meanwhile, uploading private personal files to third-party cloud search or external LLM APIs compromises privacy, wastes bandwidth, and incurs ongoing costs.

---

## 2. Project Goals

1. **Build a Local-First Knowledge & File Agent**: Keep document content, embeddings, indexes, and LLM inference on the user's machine.
2. **Learn Core AI Systems Engineering**: Build deep practical understanding of Model Context Protocol (MCP), RAG pipelines, hybrid retrieval (BM25 + dense embeddings + reranking), clustering, incremental indexing, and agent safety boundaries.
3. **Handle Real-World Scale Safely**: Design for ~400 GB without re-scanning unchanged files, exhausting 15.3 GB system RAM, or risking accidental deletion/modification of personal files.
4. **Incremental, Verifiable Delivery**: Work milestone-by-milestone starting on a small isolated test folder before indexing larger personal directories.

---

## 3. Core Features

### Feature 1: Intelligent Hybrid File Search
- **Keyword Search (Exact & Phrase)**: SQLite FTS5 (`bm25()`) for literal symbols, acronyms (e.g., `DBMS`, `SHA-256`), and exact terms.
- **Semantic Search**: Dense vector similarity via Sentence Transformers (`BAAI/bge-small-en-v1.5`) + `NumpyVectorStore` (exact cosine similarity; FAISS is not used) to match concepts even when query words are absent.
- **Hybrid Fusion & Optional Reranking**: Reciprocal Rank Fusion (RRF) combining lexical and semantic ranks, with optional cross-encoder reranking over top candidates.
- **Structured Results**: Filename, full path, file type, matched snippet, page/slide/sheet provenance (when available), and relevance score.

### Feature 2: Conversational File Search
- Maintains short-term session state referencing the most recent ranked result set (`#1`, `#2`, ...), active directory scope, and recent queries.
- Supports natural follow-ups such as *"Open the second one"*, *"Find the section about embeddings"*, or *"Compare the information in these three documents"*.

### Feature 3: Duplicate & Similar Document Detection
- **Exact Duplicates**: Streaming SHA-256 content hashing identifies byte-identical files regardless of filename or folder location.
- **Semantically Similar Documents**: Document-level and chunk-level vector comparisons identify overlapping drafts, versions, or related notes, highlighting shared snippets.
- **Safety Invariant**: Never automatically deletes duplicates.

### Feature 4: Automatic Topic Organization
- Clusters indexed documents by semantic content (e.g., Machine Learning, Deep Learning, Generative AI, DBMS, Operating Systems, Statistics, Data Science, Programming).
- Creates **virtual topic collections** in SQLite first without modifying disk paths.
- Physical folder organization requires generating an explicit move plan and receiving human confirmation.

### Feature 5: Document Opening & Navigation
- Launches approved files in their default Windows application (`os.startfile`) or viewer-supported page deep links where verifiable.
- Provides in-app text/page previews inside Filemind when viewer page jumping isn't natively supported by the OS association.
- Strictly verifies launch status before claiming a document was opened.

---

## 4. Scope & Non-Goals

### In Scope
- Windows 11 local directories explicitly approved by the user.
- Document formats: PDF, DOCX, PPTX, XLSX, TXT, Markdown, and common plain-text/code files.
- Persistent incremental indexing with pause/resume, checkpoints, exclusion rules, and file size caps.
- STDIO MCP integration with `@modelcontextprotocol/server-filesystem` + policy-gated local operations.
- Local inference via Ollama (once configured) and local embedding/reranker models.
- Streamlit prototype UI (M6) followed by future PySide6 native Windows app (M8).

### Out of Scope (Unless Explicitly Approved Later)
- Paid cloud APIs, external vector databases, or uploading user documents to third-party services.
- Automatic whole-computer / full-drive indexing by default.
- Automatic deletion, overwriting, or silent physical reorganization of user files.
- Executing scripts, binaries, or macros found inside indexed folders.
- Full OCR pipeline for scanned/image-only PDFs in the initial milestones (instead, zero-text PDFs will be explicitly flagged as `needs_ocr`).

---

## 5. Expected Outcome

A clean, modular, well-tested personal AI knowledge management application that demonstrates production-minded AI engineering practices while remaining lightweight enough to run comfortably alongside normal Windows workloads on the target laptop (15.3 GB RAM, 8 GB RTX 5050 GPU).
