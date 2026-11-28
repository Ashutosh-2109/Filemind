# Project State Snapshot — Filemind

*Last Updated: 2026-11-29*

## Current Milestone
**Milestone 5: Duplicate Detection & Topic Organization** — **Complete & Verified** (32/32 pytest tests passing).

## Completed Functionality
- **Milestone 1 (Security, Audit & MCP)**: `PathGuard`, SQLite WAL `AuditLogger`, fail-closed `ApprovalGate`, STDIO `@modelcontextprotocol/server-filesystem@2.4.1` client, and `LocalFilesystemOps`.
- **Milestone 2 (Extraction, Incremental Indexing & FTS5 Keyword Search)**: Text/code, PDF (`pymupdf`), DOCX, PPTX, XLSX extractors, section-aware chunker, streaming SHA-256 + move detection + deletion reconciliation + pause/resume checkpoints, and safe FTS5 BM25 search.
- **Milestone 3 (CUDA Embeddings, Exact NumPy Vector Store & Hybrid RRF Search)**: `SentenceTransformerEmbedder` (`BAAI/bge-small-en-v1.5` on RTX 5050 CUDA), `NumpyVectorStore` (no FAISS), `VectorIndexSynchronizer`, and `HybridRetriever`.
- **Milestone 4 (Conversational Orchestrator, Ollama `qwen2.5:7b` & Safe Opening)**: `OllamaClient`, `ConversationState`, `AgentOrchestrator`, `read_document_preview`, honest OS opening, and interactive CLI.
- **Milestone 5 (Duplicates, Semantic Similarity & Topic Organization)**:
  - `app/retrieval/doc_vectors.py`: Shared normalized document-level embedding pooler using `NumpyVectorStore.reconstruct()`.
  - `app/duplicate_detection/detector.py`: Read-only SHA-256 duplicate grouping (`find_exact_duplicates`) and semantic near-duplicate detection (`find_similar_documents`) with common terms & overlapping sections.
  - `app/topic_organization/organizer.py`: `TopicOrganizer` creating virtual SQLite topic collections (`HDBSCAN` / `KMeans` / `Agglomerative` via `scikit-learn`, TF-IDF keywords, optional `qwen2.5:7b` cluster naming, safe Windows folder sanitization) plus approval-gated MCP physical move execution (`reattach_moved_file` keeps SQLite/FTS5/vectors in sync).

## Current Implementation Status
- **Environment**: `.venv` (Python 3.12.10, `torch 2.11.0+cu128`, `sentence-transformers 6.3.0`, `numpy 2.5.5`, `scikit-learn 1.9.1`, `pymupdf`, Office libs, `mcp 2.3.0`), `Ollama 0.40.19` with `qwen2.5:7b` (`Q4_K_M`), repo-local `user.email` set to `ashutoshchandrakantpandey2@gmail.com`.
- **Not Yet Implemented (Upcoming Milestones)**: `watchdog` live filesystem monitor + Streamlit UI (M6); 400 GB inventory profiler & scale tuning (M7); PySide6 desktop app (M8).

## Known Issues & Risks Notes
1. **Windows Application Control**: `faiss-cpu` remains unused (`ADR-004` uses `NumpyVectorStore`).
2. **VRAM Budget (`4.7 GB / 8.1 GB`)**: `qwen2.5:7b` (`Q4_K_M`) + `bge-small-en-v1.5` fit inside 8 GB VRAM cleanly at `num_ctx=4096` with `keep_alive="5m"`.

## Next Recommended Task
Proceed to **Milestone 6**: Install `watchdog` and `streamlit` into `.venv`, build the debounced `watchdog` incremental sync service + startup reconciliation, and build the modular Streamlit prototype UI (chat, folder selection, live indexing progress, previews, duplicates, virtual topics, and approval confirmations).
