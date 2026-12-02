# Tasks — Filemind

Status Key: `[ ]` Pending | `[/]` In Progress | `[x]` Completed | `[!]` Blocked / Needs Approval

---

## Milestone 0: Planning, Environment Audit & Repository Setup
- [x] Inspect workspace and Windows development environment (Python, Node/npx, GPU/VRAM, RAM, disk, Ollama, Git)
- [x] Evaluate Hybrid MCP + Custom Python Indexing architecture
- [x] Inspect `@modelcontextprotocol/server-filesystem` tool capabilities and gaps
- [x] Compare LangGraph vs. plain Python orchestration
- [x] Evaluate storage, retrieval, embedding, extraction, and UI candidates
- [x] Rename project to **Filemind** and update living documentation suite (`README.md` + `docs/*.md`)
- [x] Obtain approval for Python 3.12 upgrade, `BAAI/bge-small-en-v1.5`, and GitHub repo `Ashutosh-2109/Filemind.git`
- [x] Initialize isolated `.git` repository, `.gitignore`, and push documentation baseline to `origin/main`
- [x] Obtain explicit sign-off on proposed stack and permission to begin Milestone 1

---

## Milestone 1: Scaffolding, Security Layer & MCP Integration
- [x] Install Python 3.12.10 and create dedicated `.venv` with Milestone 1 dependencies (`mcp 2.3.0`, `PyYAML`, `send2trash`, `pytest`, `pytest-asyncio`) + pinned `@modelcontextprotocol/server-filesystem@2.4.1`
- [x] Implement `app/core/config.py`, `app/core/path_guard.py`, `app/core/approval.py`, and `app/core/audit_log.py`
- [x] Implement `app/mcp/client.py` (STDIO connection to `@modelcontextprotocol/server-filesystem@2.4.1`)
- [x] Verify live `list_tools()` output and implement `--read-only` / `--confine-roots` + client-side policy filter & approval wrapper
- [x] Implement `app/filesystem/local_ops.py` (`copy_file`, `send2trash` delete, `os.startfile` open)
- [x] Create small synthetic test corpus under `tests/fixtures/sample_corpus/`
- [x] Write and pass security + MCP integration tests (`pytest`)

---

## Milestone 2: Extraction & Persistent Incremental Indexing
- [x] Implement SQLite schema (`approved_roots`, `files`, `chunks`, `chunks_fts`, `vector_tombstones`, `indexing_runs`)
- [x] Implement format extractors (`txt/md/code`, `PyMuPDF`, `python-docx`, `python-pptx`, `openpyxl`)
- [x] Implement section-aware chunker with page/slide/sheet provenance
- [x] Implement incremental scanner (exclusion rules, size cap, OneDrive placeholder check, SHA-256 hashing, move detection, checkpoints, pause/resume, failed-file retry tracking)
- [x] Write and pass incremental indexing & FTS5 keyword search tests (`FTSKeywordSearcher`)

---

## Milestone 3: Embeddings, NumPy Vector Store & Hybrid Retrieval (No FAISS)
- [x] Install CUDA PyTorch (`torch 2.11.0+cu128`), `sentence-transformers`, and verify RTX 5050 GPU support (uninstalled `faiss-cpu` after Windows Application Control blocked unsigned `_swigfaiss.pyd`)
- [x] Implement batched `SentenceTransformerEmbedder` (`BAAI/bge-small-en-v1.5` on RTX 5050 CUDA + CPU fallback) and `CrossEncoderReranker`
- [x] Implement persistent `NumpyVectorStore` (`app/retrieval/vector_store.py`) with atomic saves, `remove_ids`, and `reconstruct` (FAISS is not used)
- [x] Implement crash-safe `VectorIndexSynchronizer` consuming `chunks.embedded = 0` and `vector_tombstones`
- [x] Implement `HybridRetriever` (FTS5 BM25 + `NumpyVectorStore` cosine + Reciprocal Rank Fusion + optional reranker + metadata filters)
- [x] Evaluate search quality across keyword-only, semantic-only, hybrid, and real BGE-CUDA test queries (`pytest`)

---

## Milestone 4: Conversational Agent, Local LLM & Document Opening
- [x] Install/verify Ollama (`0.40.19`) and pull `qwen2.5:7b` (`Q4_K_M`, 7.6B params)
- [x] Implement `AgentOrchestrator` (`app/agent/orchestrator.py`) with `ConversationState` (`last_results` context)
- [x] Implement deterministic follow-up resolver (*"open the second one"*, *"find section about..."*)
- [x] Implement grounded multi-document comparison & citation formatting (`OllamaClient` + `<untrusted_document_content>` fences)
- [x] Implement human approval gate for any mutating request (`PendingAction` + `confirm`/`cancel`)
- [x] Implement verified document opening + in-app page/snippet preview fallback (`app/filesystem/preview.py`)
- [x] Verify all core query workflows via automated tests (`28/28` passing) and live `bge-small-en-v1.5` + `qwen2.5:7b` GPU smoke check

---

## Milestone 5: Duplicate Detection & Topic Organization
- [x] Implement exact duplicate detection (SHA-256 grouping + reclaimable byte summary in `app/duplicate_detection/detector.py`)
- [x] Implement semantic near-duplicate detection (`app/retrieval/doc_vectors.py` + chunk-level overlap snippets)
- [x] Implement topic clustering (`HDBSCAN` + `KMeans`/`Agglomerative` fallback via `scikit-learn`) and SQLite virtual collections (`topics`, `file_topics`)
- [x] Implement optional `qwen2.5:7b` topic label generation from cluster TF-IDF keywords/snippets
- [x] Implement approval-gated physical reorganization via MCP + SQLite/FTS5 index reconciliation
- [x] Write and pass duplicate & clustering tests (`tests/test_duplicates_and_topics.py`)

---

## Milestone 6: Streamlit UI & Live Filesystem Watching
- [x] Install `watchdog` and `streamlit` into `.venv`
- [x] Implement `watchdog` debounced file monitor (`app/indexing/watcher.py`) + `IncrementalIndexer.sync_paths`
- [x] Implement testable `WorkspaceService` controller (`app/ui/service.py`) with background pause/resume indexing & thread locking
- [x] Build Streamlit multi-view interface (`app/ui/streamlit_app.py`: Chat, Search & Previews, Duplicates & Similar, Topics & Organize, Health & Audit Log)
- [x] Verify live watcher sync, background indexing, and Streamlit `AppTest` smoke check (`tests/test_watcher_and_ui_service.py`)

---

## Milestone 7: Scale Readiness (~400 GB) & Evaluation
- [x] Build read-only Folder Inventory Profiler (`app/indexing/profiler.py` + Streamlit Health tab integration)
- [x] Wire scale config knobs (`vector_dtype: float16/float32`, `embed_batch_size`, `sync_batch_size`, `checkpoint_batch_size`) and verify 25k-vector `float16` benchmark
- [x] Re-evaluate LangGraph vs. current Python orchestrator (`ADR-012`)
- [ ] Incrementally onboard user-approved folders after dry-run review (awaiting explicit user folder selection)

---

## Milestone 8: Native Desktop UI (PySide6) — Complete
- [x] Design PySide6 desktop shell (`app/ui/desktop/`), worker thread signals (`BackgroundTaskRunner` + `_CallbackBridge`), native folder picker, confirmation banners, system tray, and preview pane
- [x] Migrate UI layer cleanly while reusing `WorkspaceService` (`app/ui/desktop_app.py`) and verify offscreen GUI tests (`tests/test_desktop_ui.py`)

---

# Phase 2 Roadmap (FileMind FastAPI + React Redesign)

## Phase 2 Milestone 1: Existing System Audit
- [x] Audit docs, codebase, MCP client, extractors, indexing, retrieval limits, and permissions
- [x] Run controlled 8-case semantic benchmark (`Precision@K`, `Recall@K`, `MRR`, `nDCG@10`) and diagnose 5-file limit root causes
- [x] Obtain user approval on OCR (`rapidocr-onnxruntime`), `React` frontend, noise exclusions, combined output formats, and boot Read-Only policy

## Phase 2 Milestone 2: FastAPI Backend Migration
- [x] Implement logging (`app/core/logging_config.py`), granular `WriteScopes` (`app/core/approval.py`), and `FileMindRuntime` (`app/services/runtime.py`)
- [x] Implement FastAPI application, Pydantic v2 schemas, SSE indexing stream, and route modules (`app/api/`)
- [x] Preserve MCP STDIO (`rename_file` vs `move_file`), SQLite WAL/FTS5, `NumpyVectorStore`, and `AgentOrchestrator` async flow
- [x] Remove Streamlit UI (`app/ui/streamlit_app.py`) and uninstall `streamlit` dependency after validation (`tests/test_fastapi_backend.py`)

## Phase 2 Milestone 3: Search & Indexing Improvements
- [x] Fix 5-file retrieval cap, chunk-pool over-fetch for `group_by_file`, relevance floor, rerank calibration, and configurable pagination
- [x] Apply `~$` lockfile, `.next`/`dist`/`build`, and `>2 MB` CSV/HTML noise filters
- [x] Implement periodic vector checkpoint saves, rich stage/elapsed/percentage progress logs, and process-isolated per-file extraction timeout

## Phase 2 Milestone 4: React Dashboard & UI/UX
- [x] Build 4-option React dashboard (`Chat`, `Exact Duplicate Detection`, `Topic Organization`, `Health Audit`) + Settings/Indexing drawer connected to FastAPI

## Phase 2 Milestone 5: Exact Duplicates & Topic Combination
- [x] Polish strict SHA-256 duplicate UI (`mtime`, paths, sizes) and interactive user-selected combined document workflow (`.md`, `.docx`, `.txt`, `.pdf`)

## Phase 2 Milestone 6: Health Audit & Permissions
- [x] Expand `/api/health/audit` with drift checks (`missing`, `modified`, `unindexed`) and `psutil` + CUDA VRAM telemetry

## Phase 2 Milestone 7: OCR Integration (`rapidocr-onnxruntime`)
- [x] Install `rapidocr-onnxruntime` and wire timeout-bounded fallback OCR into extraction for scanned PDFs

## Phase 2 Milestone 8: Complete Verification & Final Report
- [x] Execute full API contract matrix, React button/Vitest suite, timeout/OCR tests, live HTTP E2E check, and sync docs
