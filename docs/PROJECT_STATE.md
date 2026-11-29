# Project State Snapshot — Filemind

*Last Updated: 2026-11-29*

## Current Milestone
**Milestone 7: Scale Readiness (~400 GB) & Evaluation** — **Tooling Complete & Verified** (`37 passed in 48.37s`, 0 warnings).

## Completed Functionality
- **Milestones 1–6**: Security (`PathGuard`, `AuditLogger`, `ApprovalGate`), STDIO MCP (`@modelcontextprotocol/server-filesystem@2.4.1`), `LocalFilesystemOps`, extractors & chunker, SQLite WAL + FTS5 incremental indexer, `BAAI/bge-small-en-v1.5` (RTX 5050 CUDA), `NumpyVectorStore` (no FAISS), hybrid RRF + reranking, Ollama `qwen2.5:7b` (`Q4_K_M`) `AgentOrchestrator` + CLI, exact & semantic duplicate detection, HDBSCAN/KMeans virtual & gated physical topic organization, `watchdog` live sync, and 5-tab Streamlit UI.
- **Milestone 7 (Scale Readiness & Evaluation)**:
  - `app/indexing/profiler.py`: Stat-only dry-run `FolderProfiler` + CLI (`python -m app.indexing.profiler --root ...`) + `WorkspaceService.profile_workspace()` + Streamlit Health tab trigger.
  - `app/core/config.py`: Scale tuning knobs (`vector_dtype="float16"/"float32"`, `embed_batch_size`, `sync_batch_size`, `checkpoint_batch_size`) wired through CLI and `WorkspaceService`.
  - `docs/DECISIONS.md` (`ADR-012`): Completed evaluation keeping plain-Python `AgentOrchestrator` over LangGraph for v1.0.

## Current Implementation Status
- **Environment**: `.venv` (Python 3.12.10), `Ollama 0.40.19` + `qwen2.5:7b`, `@modelcontextprotocol/server-filesystem@2.4.1`.
- **Not Yet Implemented / Pending User Direction**: Onboarding real personal directories (always starts with explicit user dry-run via `FolderProfiler`), and **Milestone 8 (Native Windows PySide6 Desktop UI)**.

## Known Issues & Risks Notes
1. **Windows Application Control**: `faiss-cpu` remains unused (`ADR-004` uses `NumpyVectorStore`).
2. **Large-Folder Onboarding**: Run `python -m app.indexing.profiler --root "<folder>"` first and consider switching `retrieval.vector_dtype: "float16"` in `config/local_settings.yaml` before indexing >100k chunks.

## Next Recommended Task
Either dry-run profile a real user-chosen study folder (`python -m app.indexing.profiler --root ...`) before onboarding it, or proceed to **Milestone 8 (Native Windows Desktop UI with PySide6)**.
