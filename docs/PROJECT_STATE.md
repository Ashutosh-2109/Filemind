# Project State Snapshot — Filemind

*Last Updated: 2026-11-28*

## Current Milestone
**Milestone 0: Architecture, Environment Audit & Repository Setup** (Planning complete; awaiting final Milestone 1 green light).

## Completed Functionality
- None (per Milestone 0 planning rules, **no application code has been written, no project packages installed, and no drives scanned**).
- Completed system/runtime audit and MCP server specification review.
- Completed documentation baseline in `README.md` and `docs/`, renamed to **Filemind**.
- Approved choices recorded: Python version change (target Python 3.12), `BAAI/bge-small-en-v1.5` embeddings, and GitHub repo `https://github.com/Ashutosh-2109/Filemind.git`.

## Current Implementation Status
- **Workspace**: Documentation (`README.md`, `docs/*.md`) and `.gitignore` committed and pushed to `https://github.com/Ashutosh-2109/Filemind.git` (`main` branch).
- **Environment Notes**:
  - OS/Hardware: Windows 11 Home (64-bit), Ryzen 7 250, 15.31 GB RAM (~2.07 GB free during inspection), RTX 5050 Laptop GPU (8151 MiB VRAM), `C:` 209.9 GB free, `A:` 130.4 GB free.
  - Python: `3.10.10` and `3.14.3` currently installed (`py -0p`); `winget` available to add Python `3.12` for clean `mcp >=3.11` + ML/GUI wheel support.
  - Node/MCP: `node v24.14.1`, `npm 11.11.0`, `npx 11.11.0`; `@modelcontextprotocol/server-filesystem` at `2.4.1`.
  - Local LLM: `ollama` CLI not currently installed/on PATH (`~/.ollama/models` folders are empty).

## Known Issues & Risks Identified
1. **Python Version Split**: Default `3.10.10` is below `mcp` minimum (`>=3.11`), and `3.14.3` wheel availability for CUDA `torch` / `PySide6` / `hdbscan` lags behind `3.12`. Approved to switch to Python `3.12`.
2. **MCP Tool Coverage Gaps**: `@modelcontextprotocol/server-filesystem` lacks `delete_file`, `copy_file`, and OS `open_file`, requiring a policy-gated `app/filesystem/` local wrapper alongside MCP.
3. **Tight System RAM (~2 GB free of 15.3 GB)**: Indexing and local LLM must stream data, keep indexes disk-backed (SQLite + FTS5 + FAISS), and offload embeddings/LLM to the 8 GB RTX 5050 GPU carefully.
4. **Windows OneDrive Placeholders & PDF Page Navigation**: Indexing must skip cloud-only placeholders (`FILE_ATTRIBUTE_OFFLINE` / recall attributes), and PDF page navigation requires viewer-specific handling or in-app `PyMuPDF` previews.

## Next Recommended Task
Confirm remaining proposed stack choices in [DECISIONS.md](DECISIONS.md) (SQLite WAL + FTS5 + FAISS `IndexIDMap2`, plain Python orchestration for M1–M4, `@modelcontextprotocol/server-filesystem` + `local_ops.py`) and explicitly approve starting **Milestone 1**.
