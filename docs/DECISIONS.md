# Architecture & Technical Decisions — Filemind

This log captures confirmed decisions, recommended architectural proposals, evaluated alternatives, and unresolved choices awaiting user approval.

---

## Legend
- **Approved**: Explicitly chosen or confirmed by the user.
- **Proposed**: Recommended by architect based on requirements and environment audit; **requires user approval before implementation**.
- **Open**: Alternatives presented; needs explicit user decision.

---

## ADR-000: Project Identity — Filemind
- **Status**: **Approved** (2026-11-28).
- **Decision**: Rename project from `RecallAI` to **Filemind**, tracked in GitHub repository `https://github.com/Ashutosh-2109/Filemind.git`.

---

## ADR-001: Hybrid MCP + Direct Python Indexing Architecture
- **Status**: **Approved** (Core user architecture selection; specific tool wrapping details **Proposed**).
- **Context**: Need both standardized, sandboxed agent filesystem access and fast indexing across ~400 GB of heterogeneous binary/text documents.
- **Decision**: Use `@modelcontextprotocol/server-filesystem` over STDIO for interactive agent filesystem tasks, and a standalone Python engine sharing the same `PathGuard` policy for bulk scanning, binary extraction, hashing, chunking, and index building.
- **Alternatives Considered**:
  1. *Pure MCP for indexing*: Too slow over JSON-RPC/STDIO; cannot stream binary PDF/DOCX/XLSX cleanly without serialization bloat.
  2. *Pure Python without MCP*: Loses standardized protocol boundary and MCP learning goals.

---

## ADR-002: MCP Server Choice & Gap Mitigation (`@modelcontextprotocol/server-filesystem`)
- **Status**: **Approved & Verified** (2026-11-28; live `v2.4.1` inspection and STDIO integration tests passed).
- **Verified Findings from `v2.4.1` Source & Live `tools/list`**:
  - Installed locally via `package.json` (`@modelcontextprotocol/server-filesystem@2.4.1`, `node v24.14.1`).
  - Exposes 10 read-only tools (`read_file`, `read_text_file`, `read_media_file`, `read_multiple_files`, `list_directory`, `list_directory_with_sizes`, `directory_tree`, `search_files`, `get_file_info`, `list_allowed_directories`) and 6 mutating tools (`write_file`, `append_file`, `edit_file`, `create_directory`, `move_file`, `copy_file`).
  - Supports `--read-only` (withholds mutating tools from `tools/list`), `--confine-roots`, and `--read-only-dir`.
  - **Does NOT expose** `delete_file` or `open_file` (OS shell launch).
- **Implemented Solution**:
  - `app/mcp/client.py` enforces `--confine-roots` + `--read-only` when in read-only mode, client-side allowlists (`mcp-types 2.3.0` snake_case annotations), `PathGuard` pre-validation, and `ApprovalGate` confirmation before any mutating MCP call.
  - Missing operations (`safe_delete` via `send2trash`, `open_document` via `os.startfile`, plus non-overwriting `copy_file` fallback) live in `app/filesystem/local_ops.py` behind the same guards and `AuditLogger`.

---

## ADR-003: Metadata & Keyword Search — SQLite (WAL) + FTS5
- **Status**: **Approved** (2026-11-28).
- **Context**: Hardware audit shows **15.31 GB total RAM** (~2.07 GB free during normal Windows activity).
- **Decision**: Use Python's built-in **SQLite** in WAL mode for metadata, file tracking, checkpoints, and audit logs, paired with **SQLite FTS5** (`bm25()`) for keyword/phrase retrieval.
- **Alternatives Considered**:
  - *`rank_bm25`*: Pure Python in-memory structure requiring full tokenized corpus in RAM; risks out-of-memory or pagefile thrashing at 400 GB scale.
  - *Separate DuckDB / Elasticsearch / OpenSearch*: Unnecessary daemon or extra memory/dependency footprint when SQLite FTS5 covers transactional metadata + lexical BM25 in one zero-config file.
- **Trade-off**: FTS5 handles standard tokenization/phrases well, though complex fuzzy typo matching requires explicit query expansion or trigram tokenizer tuning if desired later.

---

## ADR-004: Vector Store — Exact NumPy Disk Store (`NumpyVectorStore`) — NOT Using FAISS
- **Status**: **Approved & Implemented** (2026-11-28: replaced FAISS with `NumpyVectorStore` after Windows Application Control block).
- **Context**: `faiss-cpu 1.16.0` (`_swigfaiss.pyd`, unsigned) was blocked by Windows Application Control (`ImportError: DLL load failed while importing _swigfaiss: An Application Control policy has blocked this file`). We must never bypass OS Application Control policies.
- **Decision**: We are **NOT using FAISS**. Instead, Filemind implements `NumpyVectorStore` (`app/retrieval/vector_store.py`) backed by atomic `.npy` snapshots (`vectors.npy`, `ids.npy`, `meta.json`) behind a clean `VectorStore` Protocol:
  - Uses L2-normalized `float32` (with optional `float16` storage mode) for exact cosine similarity via chunked matrix multiplication (`np.argpartition` top-K).
  - Maintains 1:1 SQLite `chunks.id` mapping (`int64`), instant `remove_ids`, and `reconstruct(chunk_id)` for Milestone 5 clustering/similarity.
  - Relies exclusively on `numpy`, which is already signed/allowed alongside `torch 2.11.0+cu128` on this machine.
- **Alternatives Considered**:
  - *FAISS (`faiss-cpu`)*: Blocked by Windows Application Control on `_swigfaiss.pyd`.
  - *ChromaDB / LanceDB / Qdrant*: Heavy external dependencies that risk similar unsigned C/Rust extension issues while duplicating metadata already stored in SQLite.

---

## ADR-005: Embedding & Reranking Models (`BAAI/bge-small-en-v1.5`)
- **Status**: **Approved for Embedding Model** (2026-11-28: user approved BGE); Reranker **Proposed**.
- **Hardware Context**: NVIDIA GeForce RTX 5050 Laptop GPU with **8151 MiB (~8 GB) VRAM**.
- **Decision**:
  - Use **`BAAI/bge-small-en-v1.5`** (384-dim, 512-token context, ~130 MB) for fast indexing and strong semantic retrieval with low VRAM usage (~0.2–0.4 GB), leaving ample headroom for a local LLM.
  - Add optional `cross-encoder/ms-marco-MiniLM-L-6-v2` reranker (~90 MB) applied only to top 20–30 hybrid RRF candidates.
- **Schema Flexibility**: Database records `embedding_model` and `embedding_dim` so future upgrades trigger clean controlled re-indexing.

---

## ADR-006: Agent Orchestration — Plain Python State Machine First, Evaluate LangGraph Later
- **Status**: **Approved** (2026-11-28).
- **Decision**: Build Milestones 1–4 using a clean, typed Python `AgentOrchestrator` + `ConversationState` + `ApprovalGate`, then re-evaluate **LangGraph** in Milestone 5/7.
- **Reasoning**:
  1. **Learning clarity**: Explicit Python control flow makes tool routing, context injection, prompt-injection boundaries, and conversational result references transparent without framework magic.
  2. **Deterministic fast-paths**: Commands like *"Open the second one"* can resolve deterministically against `ConversationState.last_results[1]` without unnecessary LLM hops or hallucination risk.
  3. **Dependency restraint**: Avoids `langgraph`/`langchain-core` churn while retrieval and indexing are the critical engineering focus.
  4. **Clean upgrade path**: Keeping `AgentState`, `ToolRegistry`, and `ApprovalGate` modular makes swapping the loop to a LangGraph `StateGraph` straightforward later.

---

## ADR-007: Local LLM Runtime & Model Sizing (Ollama + Qwen 2.5 7B Q4_K_M)
- **Status**: **Approved** (2026-11-29: user approved installing Ollama locally and selected `qwen2.5:7b` Q4_K_M).
- **Hardware Fit (8 GB VRAM RTX 5050 + 15.3 GB RAM)**:
  - **`qwen2.5:7b` (`Q4_K_M`, ~4.7 GB VRAM)** runs on GPU alongside `BAAI/bge-small-en-v1.5` (~0.2–0.4 GB VRAM) when context window is bounded (`num_ctx=4096`) and Ollama unloads when idle (`keep_alive="5m"`).
  - Strong tool-calling, structured JSON intent parsing, and multi-document comparison quality without paid cloud APIs.

---

## ADR-008: Python Interpreter Version for Project Virtual Environment (Python 3.12)
- **Status**: **Approved** (2026-11-28: user approved changing Python version).
- **Environment Finding**:
  - `python` on PATH is **Python 3.10.10**, and **Python 3.14.3** is also installed (`py -0p`).
  - Official `modelcontextprotocol/python-sdk` (`mcp`) requires **`Python >=3.11`** on current releases, while Python 3.12 has full Windows wheel support for CUDA `torch`, `faiss-cpu`, `pymupdf`, `hdbscan`, `streamlit`, and `PySide6`.
- **Implementation**: Install **Python 3.12** cleanly alongside existing versions and build Filemind's isolated `.venv` on `py -3.12`.

---

## ADR-009: Document Extraction, Safe Delete & Topic Clustering Libraries
- **Status**: **Approved** (2026-11-28).
- **Selected Candidates**:
  - PDF: `PyMuPDF` (`fitz`) — fast, accurate page numbers & bounding info; note AGPL-3.0 license (acceptable for personal local tool; `pypdf` is an MIT/BSD alternative if permissive licensing is preferred).
  - Office: `python-docx`, `python-pptx`, `openpyxl` (`read_only=True` streaming).
  - Safe Delete: `send2trash` (moves to Windows Recycle Bin instead of permanent delete).
  - Filesystem Watcher: `watchdog`.
  - Topic Clustering: `hdbscan` (with `KMeans`/Agglomerative fallback) so unrelated files can stay unclustered (`-1` noise) instead of being forced into artificial topics.

---

## ADR-010: UI Progression — Streamlit (M6) -> PySide6 (M8)
- **Status**: **Approved** (2026-11-28).
- **Reasoning**: Streamlit accelerates prototyping chat, search previews, duplicates, and approval workflows in pure Python. Once core behavior stabilizes, PySide6 provides a native Windows desktop UX, low idle memory, and native dialogs without browser tabs.

---

## ADR-011: Isolated Git Repository & GitHub Remote
- **Status**: **Approved** (2026-11-28).
- **Decision**: Initialize an isolated `.git` inside `File System Agent/` (avoiding parent `C:\Users\Ashutosh Pandey\.git`), ignore `.venv/`, `data/`, and logs via `.gitignore`, and track work on `https://github.com/Ashutosh-2109/Filemind.git`.

---

## ADR-012: Milestone 7 Orchestration Evaluation — Keep Plain Python State Machine vs. LangGraph
- **Status**: **Evaluated & Recorded** (2026-11-29).
- **Context**: `ADR-006` committed to building M1–M4 in plain Python and re-evaluating LangGraph in M5/M7 once multi-step comparison, MCP dispatch, and topic organization were implemented.
- **Findings Across M1–M6**:
  - `AgentOrchestrator` (`app/agent/orchestrator.py`) covers hybrid search, deterministic ordinal coreference, PDF section lookup, multi-document comparison (`qwen2.5:7b`), MCP inspection, duplicate detection, virtual topic clustering, and multi-file approval-gated physical moves with transparent Python control flow and zero framework overhead.
  - Host RAM remains constrained (15.31 GB total, ~2 GB free under desktop load alongside 4.7 GB `qwen2.5:7b` VRAM), making extra `langgraph` / `langchain-core` dependencies unnecessary for Filemind's interactive single-turn + pending-confirmation state machine.
- **Decision**: **Keep plain-Python `AgentOrchestrator` for Filemind v1.0**. Revisit LangGraph only if a future milestone requires multi-day durable workflow checkpoints surviving process restarts or autonomous cyclical research sub-graphs.

---

## ADR-013: Native Windows Desktop UI Architecture (PySide6 6.12)
- **Status**: **Approved & Implemented** (2026-11-29).
- **Decision**: Build `app/ui/desktop/` + `app/ui/desktop_app.py` directly on top of `WorkspaceService` (`app/ui/service.py`) without duplicating business logic from `app/ui/streamlit_app.py`.
- **Technical Choices**:
  - **Thread-Safe Async Execution (`workers.py`)**: Uses dedicated per-window `QThreadPool` + `FunctionWorker(QRunnable)` with `setAutoDelete(False)` and a main-thread `_CallbackBridge(QObject)` connected via `Qt.ConnectionType.QueuedConnection`, keeping chat, hybrid search, preview loading, duplicate scans, HDBSCAN clustering, and `FolderProfiler` scans non-blocking at 60 FPS.
  - **HTML-Escaped Chat & Safe Previews**: Escapes all document snippets/messages (`html.escape`) before `QTextBrowser.setHtml` and routes file previews/opens/deletions through `WorkspaceService` (`PathGuard` + `ApprovalGate`).
  - **System Tray & Native Dialogs**: Uses `QFileDialog.getExistingDirectory`, native confirmation `QMessageBox` prompts, dark Fusion palette + QSS (`theme.py`), and `QSystemTrayIcon` when available.
  - **Headless Verification**: Verified via `QT_QPA_PLATFORM=offscreen` in `tests/test_desktop_ui.py` alongside the full regression suite.

---

## ADR-014: Phase 2 Backend & Frontend Architecture (FastAPI + React)
- **Status**: **Approved & Partially Implemented** (2026-12-02: FastAPI backend implemented in M2; React frontend queued for M4).
- **Context**: Existing UI shells coupled `WorkspaceService`, ML model loading, and SQLite access inside UI processes (`streamlit_app.py` / `desktop/`), lacked HTTP contracts, and persisted `read_only: false` on disk.
- **Decisions**:
  1. **FastAPI Backend (`app/api/`, `app/services/runtime.py`)**: Migrate orchestration and services cleanly behind typed Pydantic v2 endpoints (`/api/health`, `/api/indexing/*` + SSE, `/api/search`, `/api/chat`, `/api/duplicates/exact`, `/api/topics/*`, `/api/permissions/*`, `/api/fs/operation`). Remove Streamlit completely (`streamlit` uninstalled).
  2. **Frontend Target (`React`)**: User explicitly approved replacing Streamlit and refactoring the frontend to **React** (4 primary dashboard options: Chat, Exact Duplicate Detection, Topic Organization, Health Audit) starting in Milestone 4, backed by FastAPI HTTP/SSE and `node v24.14.1` / `npm 11.11.0`.
  3. **Boot Read-Only & Scoped Permissions**: `FileMindRuntime` always boots with `read_only=True` and empty `WriteScopes`, requiring explicit per-session Write Mode activation and operation-level scopes (`allow_create_dir`, `allow_copy`, `allow_move`, `allow_rename`, `allow_delete`, `allow_combine`).

---

## ADR-015: Fallback OCR Engine (`rapidocr-onnxruntime`)
- **Status**: **Approved by User for Milestone 7** (2026-12-02).
- **Decision**: Use **`rapidocr-onnxruntime`** (PP-OCRv4 ONNX models) strictly as a fallback when normal PDF text extraction yields zero text (`needs_ocr`).
- **Rationale**: Reuses `.venv`'s verified `onnxruntime 1.32.0` (avoiding external `tesseract.exe` setup or unsigned heavy `paddlepaddle` binaries), uses ~150–300 MB CPU RAM, and consumes **0 MB GPU VRAM**, preserving full RTX 5050 headroom for `qwen2.5:7b` + BGE.

---

## ADR-016: Indexing Noise Exclusions & Topic Document Combination Policy
- **Status**: **Approved by User & Implemented (Noise Filters in M3; Combiner Backend in M2, UI in M4/M5)** (2026-12-02).
- **Decisions**:
  1. Exclude Office temp lockfiles (`~$*`, `.~lock.*`, `.tmp`/`.crdownload`/`.part`/`.swp`/`.swo`), build-output folders (`.next`, `dist`, `build`, `.turbo`, `coverage`), and oversized (`>2 MB`) raw CSV/TSV/HTML data dumps by default (configurable via `app/core/exclusions.py` and `IndexingConfig`) to prevent dataset/bundle chunk flooding (observed at 96.4% of chunks in live `Fall sem 3` audit).
  2. Keep Topic Discovery strictly separate from document combination: support user-selected combination into `.md`, `.docx`, `.txt`, and `.pdf` (via `PyMuPDF`) only after destination preview and explicit confirmation, leaving source files untouched.

---

## ADR-017: Retrieval Calibration, Offline Model Cache & Process-Isolated Timeouts (M3)
- **Status**: **Implemented & Verified in Milestone 3** (2026-12-02).
- **Decisions**:
  1. **Semantic Threshold & Rerank Calibration**: Set `min_semantic_score = 0.46` (`BAAI/bge-small-en-v1.5` cosine floor) to reject zero-relevant false positives (`Case 6`: `7 -> 0` FPs across keyword, semantic, hybrid, and hybrid+rerank) while preserving `1.000` R@10 on relevant queries. Leave `min_rerank_score = null` by default because empirical probing showed `ms-marco-MiniLM-L-6-v2` outputs negative logits (`-8.4` to `-11.3`) on genuine dense-semantic paraphrases; let the dense floor filter noise and let the CrossEncoder reorder clean candidates (`hybrid+rerank` `MRR=1.000`, `nDCG@10=0.935`).
  2. **Over-Fetch Grouping & Limit Removal**: Use iterative candidate-pool expansion in `HybridRetriever` when `group_by_file=True` and raise `AgentOrchestrator` search defaults (`5 -> 20`, max `100`, preview slice `3 -> 8`) so a single multi-chunk textbook no longer crowds out other matching documents (`Case 8` `limit=10`: `5 -> 10` files, `R@10 = 1.000`).
  3. **Offline-First Embeddings & Spawn Ready Handshake**: Load local HF snapshots with `local_files_only=True` before network fallback (`119.8 ms` warm load vs `35.9 s` cold hub timeout stall), and require a `"ready"` IPC handshake in `IsolatedExtractorSession` (`multiprocessing.get_context("spawn")`) so worker startup/import overhead on Windows does not eat into per-file extraction timeout budgets (`per_file_timeout_seconds`).

---

## ADR-018: Health Audit Drift Telemetry, Single-Port React Static Serving & RapidOCR Fallback (M4–M8)
- **Status**: **Implemented & Verified in Milestones 4–8** (2026-12-03).
- **Decisions**:
  1. **Four-Module React Workbench + Settings Drawer**: Strictly confine top-level navigation to `Chat` (Conversational Assistant + Direct Search/Filters sub-mode), `Exact Duplicate Detection`, `Topic Organization`, and `Health Audit`, placing folder management, per-file timeout config, live SSE indexing monitor/log terminal, and Read-Only / `WriteScopes` controls inside a header-triggered Settings Drawer (`frontend/`). Serve built `frontend/dist/` from FastAPI (`GET /`) for single-command launch while retaining Vite dev proxy (`:5173`) for local development.
  2. **Non-Destructive Health Audit (`app/indexing/health_audit.py`)**: Inspect SQLite (`PRAGMA quick_check`), FTS5 integrity (`integrity-check` command + chunk parity), vector parity, disk drift (`missing`, `changed`, `unindexed`, unsupported extensions), and host telemetry (`psutil` CPU/RAM/RSS + PyTorch CUDA VRAM + SQLite/vector disk footprints) strictly read-only.
  3. **RapidOCR CPU Fallback (`app/document_processing/ocr.py`)**: Run `rapidocr-onnxruntime` only on empty-text PDF pages containing visual content (`get_images`/`get_drawings`/`get_xobjects`) inside `IsolatedExtractorSession`, tagging output pages as `Page N (OCR)` and preserving `needs_ocr` on truly blank PDFs.
