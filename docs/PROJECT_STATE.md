# Project State Snapshot — FileMind

*Last Updated: 2026-12-03*

## Current Milestone
**Phase 2 Complete (Milestones 1–8)** — FastAPI REST/SSE backend, 4-module React dashboard served via `frontend/dist/`, improved hybrid retrieval, noise exclusions, spawned per-file timeouts, vector checkpoints, expanded Health Audit (`drift` + `psutil`/VRAM), and `rapidocr-onnxruntime` CPU fallback OCR all verified.

## Completed Functionality
- **Core Engine (v1.0)**: Security (`PathGuard`, `AuditLogger`, `ApprovalGate` + `WriteScopes`), STDIO MCP (`@modelcontextprotocol/server-filesystem@2.4.1`), `LocalFilesystemOps`, extractors & chunker, SQLite WAL + FTS5 incremental indexer, `BAAI/bge-small-en-v1.5` (RTX 5050 CUDA), `NumpyVectorStore` (no FAISS), hybrid RRF + reranking, Ollama `qwen2.5:7b` (`Q4_K_M`) `AgentOrchestrator`, exact SHA-256 duplicate detection, HDBSCAN/KMeans virtual & gated topic organization, `watchdog` live sync, stat-only `FolderProfiler`, `float16` tuning, and legacy PySide6 desktop shell.
- **Phase 2 Milestone 2 (FastAPI Migration)**:
  - `app/services/runtime.py` (`FileMindRuntime`) and modular FastAPI REST/SSE application (`app/api/`) with Streamlit removed (`ADR-014`).
- **Phase 2 Milestone 3 (Search & Indexing Improvements)**:
  - **Retrieval**: Dynamic `group_by_file` candidate over-fetching, `min_semantic_score=0.46`, offline-first HF loading (`local_files_only=True`), default limit raised `5 -> 20` (`max 100`), intent-guard fixes, and empirical benchmark gains (`hybrid` `R@10=1.000`, `nDCG@10=0.918`; `hybrid+rerank` `MRR=1.000`, `nDCG@10=0.935`; `0` false positives on zero-relevant queries; `10` distinct files at `limit=10` on Case 8).
  - **Indexing & Timeout Isolation**: `~$`/`.tmp` + `.next`/`dist`/`build`/`.turbo`/`coverage` + `>2 MB` CSV/HTML exclusions (`app/core/exclusions.py`), cursor-based periodic `.npy` vector checkpoints, `files_total`/`progress_pct`/`files_remaining`/`timed_out_files` live tracking, and `IsolatedExtractorSession` spawned timeout isolation (`app/document_processing/timeout_extractor.py`).
- **Phase 2 Milestones 4–8 (React UI, Extended Health Audit, RapidOCR & Final Verification)**:
  - **Frontend (`frontend/`)**: Strictly 4 primary tabs (`Chat`, `Exact Duplicate Detection`, `Topic Organization`, `Health Audit`) + header Settings/Indexing Drawer & PreviewModal (`npm test` + `vite build` serving cleanly from FastAPI `/`).
  - **Extended Health Audit (`app/indexing/health_audit.py`)**: Non-destructive missing/changed/unindexed/unsupported drift detection, SQLite/FTS5 integrity checks, and `psutil` + CUDA VRAM + storage footprint telemetry (`ADR-018`).
  - **RapidOCR Fallback (`app/document_processing/ocr.py`)**: Process-isolated CPU ONNX OCR for image-only PDFs with `Page N (OCR)` provenance (`enable_ocr_fallback=true`, blank PDFs remain `needs_ocr`).

## Pending / Next Recommended Work
- Run against user-chosen personal folders from the web UI (`.\.venv\Scripts\python.exe -m app.api.run` -> `http://127.0.0.1:8000/`) and review OCR/index outputs.
- Optional future check: run live Chrome DevTools inspection once Chrome remote debugging (`chrome://inspect/#remote-debugging`) is active.

## Known Issues & Risks Notes
1. **Windows Application Control**: `faiss-cpu` remains unused (`ADR-004` uses `NumpyVectorStore`). `rapidocr-onnxruntime 1.4.4` passed Windows Application Control cleanly.
2. **Legacy PySide6 Shell**: Kept cleanly under `app/ui/` with existing Qt tests passing alongside the new React UI.
