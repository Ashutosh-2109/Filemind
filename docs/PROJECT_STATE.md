# Project State Snapshot — Filemind

*Last Updated: 2026-11-29*

## Current Milestone
**Milestone 8: Native Windows Desktop UI (PySide6)** — **Complete & Ready** (Milestones 1–8 implemented).

## Completed Functionality
- **Milestones 1–7**: Security (`PathGuard`, `AuditLogger`, `ApprovalGate`), STDIO MCP (`@modelcontextprotocol/server-filesystem@2.4.1`), `LocalFilesystemOps`, extractors & chunker, SQLite WAL + FTS5 incremental indexer, `BAAI/bge-small-en-v1.5` (RTX 5050 CUDA), `NumpyVectorStore` (no FAISS), hybrid RRF + reranking, Ollama `qwen2.5:7b` (`Q4_K_M`) `AgentOrchestrator` + CLI, exact & semantic duplicate detection, HDBSCAN/KMeans virtual & gated physical topic organization, `watchdog` live sync, 5-tab Streamlit UI, read-only `FolderProfiler`, `float16` / batch scale tuning, and LangGraph evaluation (`ADR-012`).
- **Milestone 8 (Native Windows Desktop UI — `PySide6 6.12`)**:
  - `app/ui/desktop/`: Modular native desktop interface (`theme.py`, `workers.py` with `QThreadPool` + `_CallbackBridge`, `widgets.py`, `sidebar.py`, `tabs_discovery.py`, `tabs_maintenance.py`, `main_window.py`) + launcher `app/ui/desktop_app.py`.
  - Features native `QFileDialog` folder picker, live indexing progress & metrics, `watchdog` toggle, async Ollama health check, inline confirmation banners, preview pane, duplicate & topic management, dry-run profiler, audit log viewer, and `QSystemTrayIcon` (`ADR-013`).
  - Offscreen GUI verification suite in `tests/test_desktop_ui.py`.

## Current Implementation Status
- **Environment**: `.venv` (Python 3.12.10), `PySide6 6.12.0`, `Ollama 0.40.19` + `qwen2.5:7b`, `@modelcontextprotocol/server-filesystem@2.4.1`.
- **Not Yet Implemented / Pending User Direction**: Onboarding Ashutosh's selected clean study folders (e.g., 5 semester/textbook folders inside `Engineering`) into permanent `config/local_settings.yaml`.

## Known Issues & Risks Notes
1. **Windows Application Control**: `faiss-cpu` remains unused (`ADR-004` uses `NumpyVectorStore`).
2. **Large-Folder Onboarding**: Run `python -m app.indexing.profiler --root "<folder>"` first and consider switching `retrieval.vector_dtype: "float16"` in `config/local_settings.yaml` before indexing >100k chunks.

## Next Recommended Task
Launch the PySide6 desktop app (`python -m app.ui.desktop_app`) or configure approved study folders in `config/local_settings.yaml`.
