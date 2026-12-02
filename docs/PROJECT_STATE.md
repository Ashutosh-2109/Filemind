# Project State Snapshot — FileMind

*Last Updated: 2026-12-02*

## Current Milestone
**Phase 2 Milestone 2: FastAPI Backend Migration** — **Complete** (FastAPI REST/SSE backend active; Streamlit removed; ready for **Milestone 3: Search & Indexing Improvements**).

## Completed Functionality
- **Core Engine (v1.0)**: Security (`PathGuard`, `AuditLogger`, `ApprovalGate` + `WriteScopes`), STDIO MCP (`@modelcontextprotocol/server-filesystem@2.4.1`), `LocalFilesystemOps`, extractors & chunker, SQLite WAL + FTS5 incremental indexer, `BAAI/bge-small-en-v1.5` (RTX 5050 CUDA), `NumpyVectorStore` (no FAISS), hybrid RRF + reranking, Ollama `qwen2.5:7b` (`Q4_K_M`) `AgentOrchestrator`, exact SHA-256 duplicate detection, HDBSCAN/KMeans virtual & gated topic organization, `watchdog` live sync, stat-only `FolderProfiler`, `float16` tuning, and PySide6 desktop shell.
- **Phase 2 Milestone 2 (FastAPI Migration)**:
  - `app/services/runtime.py` (`FileMindRuntime`): Boot-enforced Read-Only security (`enforce_read_only_boot=True`), granular `WriteScopes`, thread-safe confirmation locking, async chat/confirm with index reconciliation, SSE indexing job stream, exact-only duplicate endpoint, and `.md`/`.docx`/`.txt`/`.pdf` combined document generator.
  - `app/api/`: Modular FastAPI application (`main.py`, `schemas.py`, `mappers.py`, `dependencies.py`, `run.py`, `routes/system.py`, `indexing.py`, `search_chat.py`, `duplicates_topics.py`).
  - Removed `app/ui/streamlit_app.py` and `streamlit` dependency (`ADR-014`).

## Pending Phase 2 Milestones (User Approved)
- **M3**: Fix 5-file search cap & chunk-pool starvation, relevance threshold, `~$` / `.next` / `>2 MB` CSV/HTML exclusions, `.npy` checkpointing, rich live progress & per-file extraction timeout.
- **M4**: React dashboard (`4` primary options: Chat, Exact Duplicate Detection, Topic Organization, Health Audit) wired to FastAPI.
- **M5–M8**: Combined document UX polish, extended Health Audit (`psutil` + GPU/VRAM + drift checks), `rapidocr-onnxruntime` fallback OCR (`ADR-015`), and full API/UI/benchmark test report.

## Known Issues & Risks Notes
1. **Windows Application Control**: `faiss-cpu` remains unused (`ADR-004` uses `NumpyVectorStore`).
2. **Search Limit & Noise Filtering**: Still uses M3-pending defaults (`orchestrator.py` `limit=5`, no `.next`/CSV cap yet) until **Milestone 3** runs.

## Next Recommended Task
Proceed to **Phase 2 Milestone 3 (Search & Indexing Improvements)** upon user confirmation.
