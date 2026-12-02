# Architecture — FileMind

> **Status:** Phase 2 Milestone 2 Active — **FastAPI** (`app/api/`, `app/services/runtime.py`) serves as the separated backend API (Streamlit removed), preserving MCP STDIO, SQLite WAL + FTS5, `NumpyVectorStore`, `AgentOrchestrator`, and Ollama integration. React dashboard migration follows in Milestone 4 (`ADR-014`).

---

## 1. Architectural Pattern: FastAPI Backend + Hybrid MCP & Python Engine

FileMind separates client UI concerns from local AI/filesystem execution using FastAPI over HTTP/SSE, while splitting filesystem access cleanly across MCP and Python I/O:

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                           Frontend Client Layer                            │
│    React Dashboard (Planned M4) / Legacy PySide6 Desktop Shell (M8)        │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │ HTTP JSON + SSE (/api/*)
                                    ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                     FastAPI Backend & Runtime Layer                        │
│  • app/api/main.py & routes/* (Pydantic v2 contracts, OpenAPI /docs)       │
│  • FileMindRuntime (app/services/runtime.py) + Dedicated Indexing Worker   │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                        Agent Orchestration Layer                           │
│  • Conversation State & Result Pointers (#1..#N)                           │
│  • Intent / Tool Router + Local LLM (Ollama)                               │
│  • Approval Gate (boot read-only + granular WriteScopes + confirmation)    │
└──────────────┬─────────────────────────────────────────┬───────────────────┘
               │ Interactive / Agent FS Actions          │ Search, Analysis & Sync
               ▼                                         ▼
┌─────────────────────────────────┐       ┌──────────────────────────────────┐
│   MCP Client & Policy Filter    │       │  Custom Python Indexing & RAG    │
│ • STDIO transport (mcp SDK)     │       │ • Retrieval (FTS5 + NumPy + RRF) │
│ • Tool allowlist & safety gate  │       │ • Incremental Scanner & Watchdog │
└──────────────┬──────────────────┘       │ • Extractors (PDF/DOCX/PPTX/XLSX)│
               │ JSON-RPC / STDIO         │ • Duplicate & Topic Engines      │
               ▼                          └──────────────┬───────────────────┘
┌─────────────────────────────────┐                      │ Direct Python I/O
│ @modelcontextprotocol/          │                      │ (Shared PathGuard)
│ server-filesystem (Node/npx)    │                      ▼
└──────────────┬──────────────────┘       ┌──────────────────────────────────┐
               │                          │      Local Persistent Store      │
               ▼                          │ • SQLite (WAL) + FTS5 + AuditLog │
┌─────────────────────────────────┐       │ • Atomic .npy Vector Store       │
│   Local FS Operations Wrapper   │       └──────────────┬───────────────────┘
│ (copy, Recycle Bin, OS open)    │                      │
└──────────────┬──────────────────┘                      │
               └───────────────────┬─────────────────────┘
                                   ▼
                 User-Approved Windows Directories Only
               (Enforced by PathGuard + Junction/Symlink Check)
```

### Why Hybrid Instead of Pure MCP or Pure Python?

| Approach | Strength | Weakness at 400 GB | Verdict |
|---|---|---|---|
| **Pure MCP** (all indexing via MCP `read_text_file`) | Strict process sandbox per request | High JSON-RPC/STDIO serialization overhead across 100k+ files; binary formats (PDF/DOCX/XLSX) require inefficient base64/text wrapping instead of streaming C/Python parsers | Rejected for bulk indexing |
| **Pure Python** (no MCP) | Maximum raw I/O throughput | No standardized agent protocol, no external sandboxed server boundary, skips core MCP learning objective | Rejected |
| **Hybrid (Selected)** | **MCP STDIO** provides standardized, sandboxed interactive agent FS access; **Python Engine** handles bulk binary extraction, hashing, chunking, and vector/FTS5 indexing directly | Requires keeping one shared `PathGuard` policy consistent across both layers | **Selected** |

---

## 2. Filesystem Access Layer (MCP Server + Local Wrapper)

### 2.1 MCP Server Evaluation: `@modelcontextprotocol/server-filesystem` (`v2.4.1` Verified)
- **Package**: `@modelcontextprotocol/server-filesystem@2.4.1` (pinned locally via `package.json` for fast, offline-deterministic startup via `node`, with `npx` fallback), communicated with over **STDIO**.
- **Verified Tool Surface (from `dist/server.js` & live `tools/list`)**:
  - **Read-Only (`readOnlyHint: true`)**: `read_file` (deprecated alias), `read_text_file`, `read_media_file`, `read_multiple_files`, `list_directory`, `list_directory_with_sizes`, `directory_tree`, `search_files` (case-sensitive filename glob), `get_file_info`, `list_allowed_directories`.
  - **Mutating (`readOnlyHint: false`)**: `write_file`, `append_file`, `edit_file`, `create_directory`, `move_file`, `copy_file`.
- **Verified Server CLI Flags (`dist/index.js`) & Remaining Gaps**:
  1. **No `delete_file` tool**: Official server deliberately omits file/directory deletion.
  2. **No `open_file` tool**: Does not launch Windows desktop viewers (`os.startfile`).
  3. **Server flags verified**: `--read-only` withholds all mutating tools from `tools/list` on the server side; `--confine-roots` prevents client roots from escaping command-line directories; `--read-only-dir <dir>` supports per-root protection.

### 2.2 How the MCP Server Connects to the Agent
1. Filemind loads `approved_roots` validated by `PathGuard`.
2. `FilesystemMCPClient` spawns `@modelcontextprotocol/server-filesystem@2.4.1` as a child process via `mcp.client.stdio.stdio_client` (`StdioServerParameters`), passing `--confine-roots` (plus `--read-only` whenever `ApprovalGate.read_only=True`).
3. `ClientSession.initialize()` completes the JSON-RPC handshake without advertising client `roots`, keeping command-line `approved_roots` immutable for the session.
4. `ClientSession.list_tools()` inspects exact tool names, schemas, and `ToolAnnotations` (`read_only_hint`, `destructive_hint` in `mcp-types 2.3.0`).
5. `MCPConnectedSession.call_tool()` enforces client-side allowlists, validates every path argument via `PathGuard` before STDIO IPC, and gates all mutating calls (`create_directory`, `move_file`, `copy_file`, `write_file`, `append_file`, `edit_file`) behind `ApprovalGate` + `AuditLogger`.
6. Changing approved directories cleanly restarts the STDIO MCP subprocess with the updated root list.

### 2.3 Complementing Missing Capabilities Safely (`app/filesystem/local_ops.py`)
Operations absent from `@modelcontextprotocol/server-filesystem` (soft-delete to Windows Recycle Bin via `send2trash`, and OS file launching via `os.startfile`) plus a non-overwriting local `copy_file` live in `app/filesystem/local_ops.py`, enforcing the same `PathGuard`, `ApprovalGate`, and `AuditLogger` boundaries (and blocking executable/script extensions on `open_document`).

---

## 3. Custom Python Indexing Engine (Independent of MCP)

The indexing engine processes files directly via local Python I/O so bulk extraction never bottlenecks on MCP STDIO pipes.

```text
[Approved Roots]
       │  os.scandir + PathGuard + Exclusion Rules + Size Cap + Cloud Placeholder Check
       ▼
[Incremental Change Detector] ──(size & mtime unchanged)──► [Skip]
       │ (new or changed stat)
       ▼
[Streaming SHA-256 (1 MB chunks)] ──(hash matches moved path)──► [Update Path Metadata Only]
       │ (new or modified content)
       ▼
[Format Extractor] ──► (0-text PDF?) ──► [Mark needs_ocr / Skip]
 (PyMuPDF / python-docx / python-pptx / openpyxl / text)
       │
       ▼
[Section-Aware Chunker] (chunk_text, page/slide/sheet, offsets)
       │
       ├──► [SQLite FTS5 Insert] (Keyword / BM25 Index)
       └──► [Batched BGE Embeddings (BAAI/bge-small-en-v1.5, RTX 5050 / CPU)] ──► [NumpyVectorStore (.npy)]
```

### Key Design Properties
- **Fast Pre-Filter**: Checks `(normalized_path, size_bytes, mtime_ns)` against SQLite before reading or hashing file contents.
- **Move Awareness**: If a file moves or is renamed within approved roots, matching SHA-256 avoids expensive re-extraction and re-embedding.
- **Checkpointing & Crash Recovery**: Commits SQLite batches every $N$ files (e.g., 25–50 files) and writes `NumpyVectorStore` snapshots atomically (`write .tmp -> fsync -> replace`). Interrupted runs resume from the last committed state.
- **Windows Cloud Placeholder Protection**: Checks Windows file attributes (`FILE_ATTRIBUTE_OFFLINE` / `FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS`) so scanning OneDrive-synced folders doesn't accidentally force-download gigabytes of cloud-only files.
- **Live Sync + Reconciliation**: `watchdog` captures create/modify/move/delete events with a debounce queue; a startup/periodic reconciliation walk catches offline edits.

---

## 4. Storage & Retrieval Architecture

### SQLite (WAL Mode) + FTS5
Stores normalized schema across:
- `approved_roots`: configured root directories and active flags.
- `files`: `id`, `path`, `root_id`, `filename`, `ext`, `size_bytes`, `mtime_ns`, `sha256`, `status` (`indexed`, `failed`, `needs_ocr`, `skipped_size`, `deleted`), `error_message`, `last_indexed_at`, `topic_id`.
- `chunks`: `id` (integer primary key mapped 1:1 to `NumpyVectorStore` `ids.npy`), `file_id`, `chunk_index`, `page_or_section`, `char_start`, `char_end`, `text`.
- `chunks_fts` (FTS5 virtual table): indexed text content synced via SQLite triggers/transactions for BM25 ranking and snippet extraction.
- `topics` / `file_topics`: virtual topic clusters, labels, and confidence scores.
- `indexing_runs`: checkpoint logs, processed counts, elapsed time, pause/resume state.
- `audit_log`: timestamp, actor (`agent` / `user`), operation, source, destination, approval status, outcome.

### Vector Store (`NumpyVectorStore` — Not Using FAISS)
- Uses `NumpyVectorStore` (`app/retrieval/vector_store.py`) storing L2-normalized `BAAI/bge-small-en-v1.5` embeddings (`384` dims, `float32` or `float16`) and `int64` SQLite `chunks.id` mappings in atomic `.npy` snapshots (`vectors.npy`, `ids.npy`, `meta.json`).
- **Why not FAISS**: `faiss-cpu` (`_swigfaiss.pyd`) was blocked by Windows Application Control on this host. NumPy exact cosine search (`vectors @ query` with `np.argpartition` over blocks) avoids unsigned binary blocks, keeps dependencies lean, supports `remove_ids`, and implements `reconstruct(chunk_id)` for Milestone 5 clustering/similarity.

### Hybrid Retrieval Pipeline
1. **Query Analysis**: Extract optional metadata filters (`extensions`, `modified_after_ns`, `file_id`) and apply BGE's retrieval query prefix during dense query encoding.
2. **Parallel Candidate Fetch**:
   - Top-$K$ lexical candidates from SQLite FTS5 (`bm25()`, combining `"all"` and `"any"` token passes).
   - Top-$K$ semantic candidates from `NumpyVectorStore` (over-fetching when metadata filters are active).
3. **Reciprocal Rank Fusion (RRF)**:
   $$\text{RRF}(c) = \frac{1}{k + r_{\text{fts}}(c)} + \frac{1}{k + r_{\text{vec}}(c)} \quad (k = 60)$$
   Fuses lexical and dense ranks cleanly without calibration instability.
4. **Optional Cross-Encoder Rerank**: Reranks top 20 fused chunks using `cross-encoder/ms-marco-MiniLM-L-6-v2` when requested.
5. **Grouping & Result Shaping**: Groups best chunks per document (`group_by_file=True`) while tracking all `matched_sections`, or keeps chunk-level hits (`group_by_file=False`) for intra-document section lookup.

---

## 5. Agent Orchestration & Conversational Memory

### Orchestration Design (Implemented: Plain Python State Machine — ADR-006)
Milestones 1–4 implement a transparent Python `AgentOrchestrator` (`app/agent/orchestrator.py`):
- **`ConversationState`** (`app/agent/state.py`): Holds bounded chat turns, `active_file`, `last_results: list[ResultReference]` (mapping ordinal references like *"the second one"* or *"these three documents"* deterministically to verified `file_id` and `path`), and `pending_action`.
- **Tool Router**: Dispatches across:
  - Hybrid Retrieval (`HybridRetriever`, intra-document `file_id` section search, `IndexStore.list_recent_files`).
  - MCP Read Tools (`FilesystemMCPClient`: `list_directory`, `list_allowed_directories`, `get_file_info`).
  - Document Preview & Opening (`read_document_preview` for exact PDF page/text previews + `LocalFilesystemOps.open_document` with honest launch verification).
  - Local LLM (`OllamaClient` on `127.0.0.1:11434` running `qwen2.5:7b` `Q4_K_M`, `num_ctx=4096`) for grounded synthesis and multi-document comparison using `<untrusted_document_content>` fences.
  - Gated Mutations (`move_file`, `create_directory`, `safe_delete`) -> records a `PendingAction` and pauses until the user explicitly confirms (`confirm`/`cancel`) through `ApprovalGate`.
- **Future Evaluation**: Re-evaluate **LangGraph** once multi-step interactive planning graphs and cross-session durable workflow checkpoints become beneficial (Milestone 5/7).

---

## 6. Security & Filesystem Safety Model

**Core Principle:** *Never treat an LLM prompt or tool docstring as a security boundary. Enforce every security invariant deterministically in code.*

1. **Read-Only Default**: Mutating tools are disabled or blocked behind `ApprovalGate` by default.
2. **Canonical Path Validation (`PathGuard`)**:
   - Normalize paths via `Path.resolve(strict=...)`.
   - Verify target lies inside an `approved_root` using `is_relative_to()` (also prevents Windows case-sensitivity bypasses and `..` traversal).
   - Detect and block symlink/junction escapes pointing outside approved roots.
3. **Hard System Exclusions**: Always reject OS/sensitive paths (`C:\Windows`, `Program Files`, `AppData`, `$RECYCLE.BIN`, `System Volume Information`, `.ssh`, `.git`, `.venv`).
4. **Prompt Injection Resistance**: Document snippets read from disk or returned by MCP are fenced as untrusted data; only explicit user UI clicks/confirmations unlock state-changing operations.
5. **No Execution**: Discovered files are never passed to `subprocess`, `eval`, or shell execution—only parsed by safe data extractors or opened via OS document association upon user request.
6. **Soft Deletion Only**: When file deletion is explicitly approved, move to the Windows Recycle Bin (`send2trash`) rather than permanent `os.unlink`.
7. **Audit Logging**: Every mutating attempt (approved, rejected, succeeded, failed) is logged persistently in SQLite `audit_log`.
