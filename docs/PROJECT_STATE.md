# Project State Snapshot — FileMind

*Last Updated: 2026-12-02*

## Current Milestone
**Phase 2 Milestone 3: Search & Indexing Improvements** — **Complete** (over-fetch retrieval, relevance thresholding, noise exclusions, vector batch checkpoints, rich API progress/percentage logs, and process-isolated per-file timeouts verified; ready for **Milestone 4: React Dashboard & UI/UX**).

## Completed Functionality
- **Core Engine (v1.0)**: Security (`PathGuard`, `AuditLogger`, `ApprovalGate` + `WriteScopes`), STDIO MCP (`@modelcontextprotocol/server-filesystem@2.4.1`), `LocalFilesystemOps`, extractors & chunker, SQLite WAL + FTS5 incremental indexer, `BAAI/bge-small-en-v1.5` (RTX 5050 CUDA), `NumpyVectorStore` (no FAISS), hybrid RRF + reranking, Ollama `qwen2.5:7b` (`Q4_K_M`) `AgentOrchestrator`, exact SHA-256 duplicate detection, HDBSCAN/KMeans virtual & gated topic organization, `watchdog` live sync, stat-only `FolderProfiler`, `float16` tuning, and legacy PySide6 desktop shell.
- **Phase 2 Milestone 2 (FastAPI Migration)**:
  - `app/services/runtime.py` (`FileMindRuntime`) and modular FastAPI REST/SSE application (`app/api/`) with Streamlit removed (`ADR-014`).
- **Phase 2 Milestone 3 (Search & Indexing Improvements)**:
  - **Retrieval**: Dynamic `group_by_file` candidate over-fetching, `min_semantic_score=0.46`, offline-first HF loading (`local_files_only=True`), default limit raised `5 -> 20` (`max 100`), intent-guard fixes, and empirical benchmark gains (`hybrid` `R@10=1.000`, `nDCG@10=0.918`; `hybrid+rerank` `MRR=1.000`, `nDCG@10=0.935`; `0` false positives on zero-relevant queries; `10` distinct files at `limit=10` on Case 8).
  - **Indexing & Timeout Isolation**: `~$`/`.tmp` + `.next`/`dist`/`build`/`.turbo`/`coverage` + `>2 MB` CSV/HTML exclusions (`app/core/exclusions.py`), cursor-based periodic `.npy` vector checkpoints, `files_total`/`progress_pct`/`files_remaining`/`timed_out_files` live tracking, and `IsolatedExtractorSession` spawned timeout isolation (`app/document_processing/timeout_extractor.py`).

## Pending Phase 2 Milestones (User Approved)
- **M4**: React dashboard (`4` primary options: Chat, Exact Duplicate Detection, Topic Organization, Health Audit) + Settings/Indexing drawer wired to FastAPI.
- **M5–M8**: Combined document UX polish, extended Health Audit (`psutil` + GPU/VRAM + drift checks), `rapidocr-onnxruntime` fallback OCR (`ADR-015`), and full API/UI/benchmark test report.

## Known Issues & Risks Notes
1. **Windows Application Control**: `faiss-cpu` remains unused (`ADR-004` uses `NumpyVectorStore`).
2. **Legacy PySide6 Desktop Shell**: Retained cleanly under `app/ui/` with existing Qt tests passing until M4/M5 React dashboard rollout replaces it.

## Next Recommended Task
Proceed to **Phase 2 Milestone 4 (React Dashboard & UI/UX)** upon user confirmation.
