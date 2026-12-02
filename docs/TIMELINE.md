# Development Timeline — Filemind

## 2026-11-28 — Session 1: Discovery, Architecture Planning & Repo Setup (Milestone 0)
- **Activities**:
  - Audited host system (Windows 11 Home 64-bit, Ryzen 7 250, 15.31 GB RAM, RTX 5050 Laptop GPU 8 GB VRAM, Node v24.14.1).
  - Designed the hybrid MCP + custom Python indexing engine architecture and M0–M8 roadmap.
  - Renamed project to **Filemind**, initialized isolated `.git` repo on `main`, and pushed Milestone 0 docs to `https://github.com/Ashutosh-2109/Filemind.git`.

## 2026-11-28 — Session 2: Milestone 1 — Security Layer, STDIO MCP Client & Local Ops
- **Activities**:
  - Installed **Python 3.12.10** alongside existing runtimes, created `.venv`, and installed Milestone 1 Python dependencies (`mcp 2.3.0`, `PyYAML`, `send2trash`, `pytest`, `pytest-asyncio`) plus pinned `@modelcontextprotocol/server-filesystem@2.4.1` via `package.json`.
  - Inspected `@modelcontextprotocol/server-filesystem@2.4.1` source (`dist/index.js` & `dist/server.js`) and `mcp-types 2.3.0` Pydantic schemas: confirmed `--read-only`, `--confine-roots`, `copy_file`, `append_file`, and snake_case `ToolAnnotations` (`read_only_hint`, `destructive_hint`).
  - Implemented `app/core/config.py`, `app/core/path_guard.py` (approved root checks, Windows junction/symlink escape defense, protected system/repo segments, executable open blocks), `app/core/audit_log.py` (SQLite WAL), and `app/core/approval.py` (fail-closed `ApprovalGate`).
  - Implemented `app/mcp/client.py` (`FilesystemMCPClient` + `MCPConnectedSession`) and `app/filesystem/local_ops.py` (`open_document`, `copy_file`, `safe_delete` via `send2trash`).
  - Created synthetic test corpus under `tests/fixtures/sample_corpus/` and passed all 14 unit and live STDIO MCP tests via `pytest`.
- **Outcome**: Milestone 1 complete and verified. Ready to plan/implement **Milestone 2 (Document Extraction & Persistent Incremental Indexing)** upon user go-ahead.

## 2026-11-28 — Session 3: Milestone 2 — Extraction, SQLite WAL/FTS5 & Incremental Indexing
- **Activities**:
  - Added Milestone 2 extraction dependencies (`pymupdf`, `python-docx`, `python-pptx`, `openpyxl`) to `requirements.txt` and installed into `.venv`.
  - Implemented `app/document_processing/` (`models.py`, `extractors.py`, `chunker.py`) supporting plain text/code, PDF (`pymupdf` with page labels + `needs_ocr` detection for scanned PDFs), DOCX (heading/table-aware order), PPTX (slides + speaker notes), and XLSX (`read_only=True` streaming), plus section-preserving overlapping chunking.
  - Implemented `app/indexing/` (`store.py`, `hashing.py`, `win_attributes.py`, `scanner.py`) with SQLite WAL + FTS5 (`porter unicode61`), `vector_tombstones` for M3 sync, Windows cloud-placeholder skip, streaming SHA-256, `size`/`mtime_ns` fast skip, SHA-256 move detection, deletion reconciliation, checkpointing, pause/resume, and failed-file retry capping.
  - Implemented `app/retrieval/keyword.py` (`FTSKeywordSearcher`, BM25 filename+text weighting, safe query sanitization, extension & recency filtering).
  - Wrote and passed unit & integration tests across extractors, chunker, incremental indexer lifecycle, and FTS5 keyword retrieval (`21/21` pytest cases passing).
- **Outcome**: Milestone 2 complete and verified. Ready for **Milestone 3 (BGE Embeddings, FAISS Vector Index & Hybrid Search + Reranking)** upon user approval.

## 2026-11-28 — Session 4: Milestone 3 — BGE CUDA Embeddings, NumPy Vector Store (No FAISS) & Hybrid Retrieval
- **Activities**:
  - Installed CUDA PyTorch (`torch 2.11.0+cu128`), `sentence-transformers 6.3.0`, and initially `faiss-cpu 1.16.0` inside `.venv`; verified `torch.cuda.is_available() == True` on `NVIDIA GeForce RTX 5050 Laptop GPU`.
  - Discovered Windows Application Control blocked unsigned `faiss/_swigfaiss.pyd`. After explicit user approval (`Option A`), uninstalled `faiss-cpu`, documented that Filemind does **not** use FAISS (`ADR-004`), and standardized on an exact NumPy vector store (`NumpyVectorStore`).
  - Implemented `app/retrieval/embeddings.py` (`SentenceTransformerEmbedder` with `BAAI/bge-small-en-v1.5` query instruction prefix + `CrossEncoderReranker`), `app/retrieval/vector_store.py` (`NumpyVectorStore` with atomic `.npy` saves, chunked `argpartition` top-K, `remove_ids`, and `reconstruct`), `app/indexing/vector_sync.py` (`VectorIndexSynchronizer`), and `app/retrieval/hybrid.py` (`HybridRetriever` with RRF fusion, metadata filters, and file grouping).
  - Verified full test suite including real `BAAI/bge-small-en-v1.5` inference on RTX 5050 CUDA against `tests/fixtures/sample_corpus/`.
- **Outcome**: Milestone 3 complete and verified. Ready for **Milestone 4 (Conversational Agent Orchestrator, Ollama LLM & Safe Document Opening)** upon user approval.

## 2026-11-29 — Session 5: Milestone 4 — Ollama (`qwen2.5:7b` Q4_K_M), Conversational Orchestrator & Previews
- **Activities**:
  - Updated repo-local Git author email to `ashutoshchandrakantpandey2@gmail.com` (`Ashutosh-2109`) for GitHub contribution attribution on Milestone 4+ commits.
  - Installed Ollama `0.40.19` locally and pulled `qwen2.5:7b` (`7.6B`, `Q4_K_M`, ~4.7 GB).
  - Implemented `LLMConfig`, `OllamaClient` (`app/agent/llm_client.py` with loopback-only enforcement), `ConversationState` (`app/agent/state.py`), `read_document_preview` (`app/filesystem/preview.py` with exact PDF page extraction), honest `navigated_to_page` reporting in `LocalFilesystemOps.open_document`, `list_recent_files` / `fetch_top_chunks_for_file` in `IndexStore`, `AgentOrchestrator` (`app/agent/orchestrator.py`), and interactive CLI (`app/agent/cli.py`).
  - Verified live `BAAI/bge-small-en-v1.5` + `qwen2.5:7b` GPU inference on RTX 5050 (~4.7 GB VRAM total used, ~32.9 tok/s) and fixed deterministic SQLite connection closing (`connect` context manager) so Windows temp DB cleanup never hits WinError 32.
  - Verified all 28 Milestone 1–4 pytest tests pass.
- **Outcome**: Milestone 4 complete and verified. Ready for **Milestone 5 (Duplicate & Similar Document Detection + Automatic Topic Organization)** upon user approval.

## 2026-11-29 — Session 6: Milestone 5 — Duplicate Detection & Automatic Topic Organization
- **Activities**:
  - Extended `IndexStore` (`app/indexing/store.py`) with `topics` & `file_topics` tables, `find_exact_duplicate_groups`, `fetch_indexed_files_with_chunks`, and virtual topic persistence.
  - Added shared `build_document_embeddings` helper (`app/retrieval/doc_vectors.py`) pooling chunk vectors reconstructed from `NumpyVectorStore`.
  - Implemented `app/duplicate_detection/detector.py` (`find_exact_duplicates` via SHA-256 + `find_similar_documents` via doc-level & chunk-level cosines + shared keywords).
  - Implemented `app/topic_organization/organizer.py` (`TopicOrganizer` with `HDBSCAN` + `KMeans`/`Agglomerative` fallback, TF-IDF keywords, optional `qwen2.5:7b` cluster naming, Windows folder sanitization, virtual SQLite collections, and MCP-backed approval-gated physical move plans).
  - Wired `"duplicates"`, `"similar documents"`, `"organize topics"`, and gated physical organization intents into `AgentOrchestrator` (`app/agent/orchestrator.py`) and `ConversationState`.
  - Added `tests/test_duplicates_and_topics.py` and verified all 32 tests pass.
- **Outcome**: Milestone 5 complete and verified. Ready for **Milestone 6 (Streamlit UI & Live Watchdog Sync)** upon user approval.

## 2026-11-29 — Session 7: Milestone 6 — Debounced Watchdog Sync, WorkspaceService & Streamlit UI
- **Activities**:
  - Added `watchdog>=4.0.0` and `streamlit>=1.39.0` to `requirements.txt` and installed into `.venv` (`watchdog 7.1.1`, `streamlit 1.67.0`).
  - Added `IncrementalIndexer.sync_paths()` (`app/indexing/scanner.py`) supporting single-file and folder-deletion incremental updates.
  - Implemented `LiveIndexWatcher` (`app/indexing/watcher.py`) using Windows `watchdog` with debouncing, Office `~$` temp lockfile exclusion, and `RLock` vector-sync safety.
  - Implemented `WorkspaceService` (`app/ui/service.py`) managing approved roots, `local_settings.yaml` persistence, background pause/resume indexing, watcher toggle, search, previews, duplicates, topic plans, and approvals.
  - Built 5-tab Streamlit UI (`app/ui/streamlit_app.py`) and verified via `LiveIndexWatcher` + `WorkspaceService` + Streamlit `AppTest` suite.
- **Outcome**: Milestone 6 complete and verified. Ready for **Milestone 7 (Scale Profiling, LangGraph Evaluation & Controlled Rollout)** upon user approval.

## 2026-11-29 — Session 8: Milestone 7 — Scale Profiler, `float16` Vector Tuning & LangGraph Evaluation
- **Activities**:
  - Implemented read-only `FolderProfiler` (`app/indexing/profiler.py`) using stat-only `os.scandir` with extension counts, oversized file warnings, cloud placeholder counts, blocked subtree reporting, heuristic vector footprint estimation, CLI (`python -m app.indexing.profiler`), and Streamlit UI integration.
  - Added scale tuning knobs (`vector_dtype` `float32`/`float16`, `embed_batch_size`, `sync_batch_size`, `checkpoint_batch_size`) in `app/core/config.py`, `config/settings.example.yaml`, `app/agent/cli.py`, and `app/ui/service.py`.
  - Evaluated LangGraph vs. the working plain-Python `AgentOrchestrator` in `ADR-012`, recommending keeping plain Python for v1.0 simplicity and minimal RAM footprint.
  - Verified 25,000 x 384 `float16` blocked cosine search (<20 MB on disk, <1s search) and full regression suite (`tests/test_profiler_and_scale.py`).
- **Outcome**: Milestone 7 readiness tooling complete; personal directories remain untouched pending explicit user folder selection or Milestone 8 (`PySide6` desktop UI).

## 2026-11-29 — Session 9: Real-Folder Dry-Run Evaluation (`Engineering`) & Milestone 8 — Native PySide6 Desktop UI
- **Activities**:
  - Ran strictly read-only `FolderProfiler` against `C:\Users\Ashutosh Pandey\Documents\Engineering` (`29,919` files / `13.24 GB`, identifying `12,504` `.json` files inside `CODING\Club Interview` vs. `900` core course/textbook files across 5 study folders) and verified read-only `float16` indexing + hybrid search + duplicate/topic analysis on `Winter Sem 4 26-27` (`77` indexed, `1,606` chunks, `0` files deleted/modified).
  - Installed `PySide6 6.12.0` cleanly into `.venv` (verified all Qt DLLs pass Windows Application Control) and pinned `PySide6>=6.8.0` in `requirements.txt`.
  - Implemented modular PySide6 desktop app under `app/ui/desktop/` (`theme.py`, `workers.py`, `widgets.py`, `sidebar.py`, `tabs_discovery.py`, `tabs_maintenance.py`, `main_window.py`) and CLI launcher `app/ui/desktop_app.py`, reusing `WorkspaceService` cleanly.
  - Added `tests/test_desktop_ui.py` (offscreen Qt tests for indexing, search/preview, chat confirmation banners, duplicates, topics, dry-run profiler, and policy toggles) and recorded `ADR-013`.
- **Outcome**: Milestone 8 Native Windows Desktop UI complete and verified.

## 2026-12-02 — Session 10: Phase 2 Audit (M1) & FastAPI Backend Migration (M2)
- **Activities**:
  - Audited entire codebase, docs, live `data/filemind.db` (`103,461` chunks — revealing 96.4% CSV/JS/HTML chunk flood, 4 `~$` lockfile failures, 15 `needs_ocr` scanned PDFs, hardcoded `limit=5` chat search, and chunk-pool starvation), and ran 8-case semantic retrieval benchmark.
  - Obtained explicit user decisions approving **FastAPI**, **React** frontend (M4), `rapidocr-onnxruntime` fallback OCR (M7), noise filters (M3), `.md`/`.docx`/`.txt`/`.pdf` document combination, and always-boot Read-Only posture (`ADR-014`, `ADR-015`, `ADR-016`).
  - Implemented `app/core/logging_config.py`, `WriteScopes` + `ApprovalGate` enhancements (`app/core/approval.py`), `audit_operation` support in `MCPConnectedSession` (with recursive single-leaf `BaseExceptionGroup` unwrapping), and thread-safe `FileMindRuntime` (`app/services/runtime.py`).
  - Built modular FastAPI backend (`app/api/main.py`, `schemas.py`, `mappers.py`, `routes/*`, `run.py`), verified all routes via `tests/test_fastapi_backend.py`, and cleanly removed `app/ui/streamlit_app.py` and the `streamlit` package.
- **Outcome**: Phase 2 Milestone 1 (Audit) and Milestone 2 (FastAPI Backend Migration) complete and verified. Ready for **Milestone 3 (Search & Indexing Improvements)**.

## 2026-12-02 — Session 11: Phase 2 Milestone 3 — Search & Indexing Improvements
- **Activities**:
  - **Search Quality & `>5`-Document Over-Fetch**: Updated `HybridRetriever` (`app/retrieval/hybrid.py`) with dynamic vector-pool expansion (`_fetch_semantic_candidates`) so large documents cannot starve distinct matching files, added `_strip_stopwords` on lexical `any` fallback, added `min_semantic_score` (`0.46`) + optional `min_rerank_score` gates, updated `SentenceTransformerEmbedder` / `CrossEncoderReranker` (`app/retrieval/embeddings.py`) to prefer `local_files_only=True`, and updated `AgentOrchestrator` (`app/agent/orchestrator.py`) to default to `20` results (`max 100`, preview `8`) with stricter duplicate/topic intent guards so technical SQL/ML queries are not misrouted.
  - **Noise Filters**: Added `app/core/exclusions.py` (`is_transient_temp_file`, `check_size_exclusion`), expanded `DEFAULT_BLOCKED_DIR_NAMES` (`.next`, `dist`, `build`, `.turbo`, `coverage`) in `app/core/path_guard.py`, and wired both into `IncrementalIndexer`, `FolderProfiler`, and `LiveIndexWatcher`.
  - **Checkpoints, Rich Progress & Per-File Timeout**: Fixed batched cursor advancement in `IndexStore.fetch_unembedded_chunks(after_id=...)` and `VectorIndexSynchronizer.sync(save_every_batches=...)`, added pre-discovery `files_total`, stage transitions, `progress_pct`, `files_remaining`, `timed_out_files`, and per-file event logs across `IndexingProgress` -> `FileMindRuntime` -> FastAPI schemas/mappers, and built `IsolatedExtractorSession` (`app/document_processing/timeout_extractor.py`) using spawned killable worker processes with a startup `"ready"` handshake (`ADR-017`).
  - **Verification**: Added `tests/test_search_and_indexing_m3.py` (48 automated tests total across the suite) and re-ran the controlled 8-case semantic benchmark (`BAAI/bge-small-en-v1.5` + `ms-marco-MiniLM-L-6-v2` on CUDA): `hybrid` improved `R@10` from `0.893 -> 1.000` and `nDCG@10` from `0.867 -> 0.918`; `hybrid+rerank` improved `MRR` from `0.905 -> 1.000` and `nDCG@10` from `0.867 -> 0.935`; Case 6 false positives dropped from `7 -> 0` across all modes; Case 8 (`limit=10`) returned `10` distinct files (with `8/8` relevant retrieved) instead of `5`.
- **Outcome**: Phase 2 Milestone 3 complete and verified. Ready for **Milestone 4 (React Dashboard & UI/UX)** upon user confirmation.

## 2026-12-03 — Session 12: Phase 2 Milestones 4–8 — React Dashboard, Extended Health Audit, RapidOCR Fallback & Final Verification
- **Activities**:
  - **Milestone 4 & 5 (`frontend/`)**: Scaffolded Vite + React + TypeScript UI (`App.tsx`, `TopHeader.tsx`, `ChatWorkspace.tsx` with Conversational Assistant + paginated Direct Search sub-mode, `ExactDuplicatesView.tsx`, `TopicOrganizationView.tsx` with independent user selection + `.md`/`.docx`/`.txt`/`.pdf` preview & confirmation combiner, `HealthAuditView.tsx`, `SettingsIndexingDrawer.tsx` with live SSE indexing progress & timeout settings, and `PreviewModal.tsx`). Hardened `.docx` combination against XML control characters and exposed `/api/config/indexing` + `/api/chat/reset` + `files_skipped_limit_or_cloud` in backend runtime/APIs.
  - **Milestone 6 (`app/indexing/health_audit.py`)**: Expanded `GET /api/health/audit` and `IndexStore.get_root_id` with SQLite `PRAGMA quick_check`, FTS5 `integrity-check`, non-destructive disk drift detection (`missing`, `changed`, `unindexed`, `unsupported`), and live `psutil` + PyTorch CUDA VRAM + DB/vector storage telemetry (`ADR-018`).
  - **Milestone 7 (`app/document_processing/ocr.py`)**: Installed `rapidocr-onnxruntime` (`1.4.4`, verified clean under Windows Application Control), wired CPU fallback OCR into `ExtractorRegistry`, `IsolatedExtractorSession` spawn workers, `IncrementalIndexer`, and `read_document_preview` (`parse_page_number` supporting `Page N (OCR)`), while keeping blank PDFs flagged `needs_ocr`.
  - **Milestone 8 (Verification & Docs Sync)**: Added `tests/test_audit_ocr_and_frontend_m6_m8.py`, expanded React Vitest tests (`4/4` passing) + production Vite build (`tsc && vite build`), and ran live FastAPI + static React Uvicorn verification (`GET /`, `/api/health`, `/api/chat`, `/api/duplicates/exact`, `/api/health/audit`). Chrome DevTools automated inspection could not attach (`DevToolsActivePort` absent because Chrome remote debugging wasn't active on the host).
- **Outcome**: Phase 2 Milestones 1–8 complete and verified across backend pytest, frontend Vitest, Vite production bundle, and semantic retrieval benchmarks.
