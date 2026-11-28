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
