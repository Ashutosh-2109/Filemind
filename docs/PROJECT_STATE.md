# Project State Snapshot — Filemind

*Last Updated: 2026-11-29*

## Current Milestone
**Milestone 6: Streamlit UI & Live Filesystem Watching** — **Complete & Verified** (34/34 pytest tests passing, including live `watchdog` sync and Streamlit `AppTest`).

## Completed Functionality
- **Milestone 1 (Security, Audit & MCP)**: `PathGuard`, SQLite WAL `AuditLogger`, fail-closed `ApprovalGate`, STDIO `@modelcontextprotocol/server-filesystem@2.4.1` client, and `LocalFilesystemOps`.
- **Milestone 2 (Extraction, Incremental Indexing & FTS5 Keyword Search)**: Text/code, PDF (`pymupdf`), DOCX, PPTX, XLSX extractors, section-aware chunker, streaming SHA-256 + move detection + deletion reconciliation + pause/resume checkpoints, and safe FTS5 BM25 search.
- **Milestone 3 (CUDA Embeddings, Exact NumPy Vector Store & Hybrid RRF Search)**: `SentenceTransformerEmbedder` (`BAAI/bge-small-en-v1.5` on RTX 5050 CUDA), `NumpyVectorStore` (no FAISS), `VectorIndexSynchronizer`, and `HybridRetriever`.
- **Milestone 4 (Conversational Orchestrator, Ollama `qwen2.5:7b` & Safe Opening)**: `OllamaClient`, `ConversationState`, `AgentOrchestrator`, `read_document_preview`, honest OS opening, and interactive CLI.
- **Milestone 5 (Duplicates, Semantic Similarity & Topic Organization)**: Exact SHA-256 duplicate grouping, doc+chunk semantic near-duplicate detection, HDBSCAN/KMeans/Agglomerative virtual collections, and gated MCP physical move plans.
- **Milestone 6 (Live Watchdog Sync & Streamlit Prototype UI)**:
  - `app/indexing/scanner.py` (`sync_paths`) + `app/indexing/watcher.py` (`LiveIndexWatcher` with debouncing, `~$` lockfile filtering, and `RLock` synchronization).
  - `app/ui/service.py` (`WorkspaceService`) + `app/ui/streamlit_app.py` (5-tab UI for Chat, Search & Previews, Duplicates & Similar, Topics & Organize, Health & Audit Log, plus sidebar Folder Manager, Read-Only toggle, Pause/Resume Indexing, and Watchdog switch).

## Current Implementation Status
- **Environment**: `.venv` (Python 3.12.10, `torch 2.11.0+cu128`, `sentence-transformers 6.3.0`, `numpy 2.5.5`, `scikit-learn 1.9.1`, `pymupdf`, Office libs, `mcp 2.3.0`, `watchdog 7.1.1`, `streamlit 1.67.0`), `Ollama 0.40.19` + `qwen2.5:7b` (`Q4_K_M`).
- **Not Yet Implemented (Upcoming Milestones)**: 400 GB read-only Folder Inventory Profiler, RAM/VRAM scale tuning & LangGraph evaluation (M7); PySide6 native Windows desktop UI (M8).

## Known Issues & Risks Notes
1. **Windows Application Control**: `faiss-cpu` remains unused (`ADR-004` uses `NumpyVectorStore`).
2. **Large-Collection Readiness**: Do not point Filemind at full personal drives until building and running the Milestone 7 read-only Folder Inventory Profiler first.

## Next Recommended Task
Proceed to **Milestone 7**: Build the read-only **Folder Inventory Profiler** (dry-run file counts, extension breakdown, total GB, oversized files, cloud placeholders), tune batch/memory caps (`float16` option), evaluate LangGraph vs. current `AgentOrchestrator`, and safely profile a real test directory.
