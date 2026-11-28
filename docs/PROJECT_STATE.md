# Project State Snapshot — Filemind

*Last Updated: 2026-11-28*

## Current Milestone
**Milestone 1: Scaffolding, Security Layer & MCP Integration** — **Complete & Verified** (14/14 pytest tests passing).

## Completed Functionality
- **Configuration (`app/core/config.py`)**: Typed YAML config loader (`config/settings.example.yaml`) defaulting to `read_only=True` and empty `approved_roots`.
- **Path Security (`app/core/path_guard.py`)**: Approved-root enforcement, drive-root and UNC/device path rejection, Windows NTFS junction (`mklink /J`) & symlink escape prevention, protected folder filtering (`Windows`, `AppData`, `.git`, `.venv`, `node_modules`, etc.), and executable-extension blocking on file opens.
- **Audit & Approvals (`app/core/audit_log.py`, `app/core/approval.py`)**: SQLite WAL `audit_log` persistence and fail-closed `ApprovalGate` blocking mutations in read-only mode or without explicit confirmation.
- **MCP STDIO Client (`app/mcp/client.py`)**: Connects to pinned `@modelcontextprotocol/server-filesystem@2.4.1`, passes `--confine-roots` (and `--read-only` when active), validates `mcp-types 2.3.0` tool annotations, pre-validates all path arguments with `PathGuard`, and gates mutating calls through `ApprovalGate`.
- **Local Operations (`app/filesystem/local_ops.py`)**: Implements `open_document` (`os.startfile` with honest failure reporting), non-overwriting `copy_file`, and Recycle Bin `safe_delete` (`send2trash`).
- **Verification**: Synthetic test corpus (`tests/fixtures/sample_corpus/`) and 14 passing pytest cases covering security, approvals, local ops, config, and live STDIO MCP read/write flows.

## Current Implementation Status
- **Environment**: `.venv` (Python 3.12.10), `node_modules/@modelcontextprotocol/server-filesystem@2.4.1`, isolated Git repo connected to `https://github.com/Ashutosh-2109/Filemind.git`.
- **Not Yet Implemented (Upcoming Milestones)**: Document extractors (`PyMuPDF`, Office), chunker, SQLite FTS5 & incremental indexer (M2); `BAAI/bge-small-en-v1.5` + FAISS (M3); Ollama agent orchestrator (M4); duplicates & clustering (M5); Streamlit UI & `watchdog` (M6).

## Known Issues & Risks Notes
1. **Windows `%TEMP%` under `AppData\Local\Temp`**: `PathGuard` intentionally blocks `AppData`, so `pytest.ini` configures `--basetemp=.pytest_cache/tmp` (gitignored) for temp test sandboxes.
2. **Ollama Not Yet Installed**: Needed before Milestone 4 (3B vs. 7B Q4 model decision open in `DECISIONS.md`).

## Next Recommended Task
Begin **Milestone 2**: Explain and build the SQLite schema (`files`, `chunks`, `chunks_fts`, `indexing_runs`), format extractors (`PyMuPDF`, `python-docx`, `python-pptx`, `openpyxl`, text), section-aware chunker, and checkpointed incremental SHA-256 scanner on the test corpus.
