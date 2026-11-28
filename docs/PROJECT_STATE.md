# Project State Snapshot — Filemind

*Last Updated: 2026-11-28*

## Current Milestone
**Milestone 2: Document Extraction & Persistent Incremental Indexing** — **Complete & Verified** (21/21 pytest tests passing).

## Completed Functionality
- **Milestone 1 (Security, Audit & MCP)**:
  - `app/core/` (`config.py`, `path_guard.py`, `audit_log.py`, `approval.py`): approved roots, Windows junction/symlink defense, SQLite WAL audit log, fail-closed `ApprovalGate`.
  - `app/mcp/client.py` & `app/filesystem/local_ops.py`: STDIO `@modelcontextprotocol/server-filesystem@2.4.1` client (`--read-only` / `--confine-roots`), `open_document`, `copy_file`, Recycle Bin `safe_delete`.
- **Milestone 2 (Extraction, Incremental Indexing & FTS5 Keyword Search)**:
  - `app/document_processing/` (`models.py`, `extractors.py`, `chunker.py`): Extractors for text/code, PDF (`pymupdf`, page labels + `needs_ocr`), DOCX (headings/tables), PPTX (slides + speaker notes), XLSX (`read_only=True`), plus section-aware overlapping chunking.
  - `app/indexing/` (`store.py`, `hashing.py`, `win_attributes.py`, `scanner.py`): SQLite WAL schema (`approved_roots`, `files`, `chunks`, `chunks_fts`, `vector_tombstones`, `indexing_runs`), streaming SHA-256, Windows cloud-placeholder skip, unchanged stat skip, move/rename detection without re-extracting, deletion reconciliation, pause/resume checkpoints, and per-file failure isolation.
  - `app/retrieval/keyword.py`: Safe FTS5 BM25 keyword search (`porter unicode61`, filename + body weighting, snippets, extension & recency filters).

## Current Implementation Status
- **Environment**: `.venv` (Python 3.12.10) with M1 + M2 packages installed, `node_modules/@modelcontextprotocol/server-filesystem@2.4.1`, isolated Git repo connected to `https://github.com/Ashutosh-2109/Filemind.git`.
- **Not Yet Implemented (Upcoming Milestones)**: `BAAI/bge-small-en-v1.5` embedder, FAISS `IndexIDMap2`, RRF hybrid search & reranking (M3); Ollama agent orchestrator (M4); duplicates & clustering (M5); Streamlit UI & `watchdog` (M6).

## Known Issues & Risks Notes
1. **Windows `%TEMP%` under `AppData\Local\Temp`**: `PathGuard` intentionally blocks `AppData`, so `pytest.ini` configures `--basetemp=.pytest_cache/tmp` (gitignored) for temp test sandboxes.
2. **Ollama Not Yet Installed**: Needed before Milestone 4 (3B vs. 7B Q4 model decision open in `DECISIONS.md`).

## Next Recommended Task
Proceed to **Milestone 3**: Explain and build the batched `BAAI/bge-small-en-v1.5` embedder (RTX 5050 CUDA + CPU fallback), persistent FAISS `IndexIDMap2` store consuming `chunks.embedded = 0` and `vector_tombstones`, Reciprocal Rank Fusion (RRF), and optional cross-encoder reranking.
