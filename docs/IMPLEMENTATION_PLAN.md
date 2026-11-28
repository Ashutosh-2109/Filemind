# Implementation Plan — Filemind

Filemind will be built iteratively across **9 structured milestones (M0–M8)**. Every milestone teaches specific engineering concepts, isolates risk on small test corpora before scaling, and requires verification tests before moving forward.

---

## Milestone 0: Architecture, Environment Audit & Documentation (Current)
- **Objective**: Audit hardware/OS/runtime constraints, evaluate the hybrid MCP architecture, align on core technical decisions, initialize the GitHub repository (`Ashutosh-2109/Filemind`), and establish living documentation.
- **Deliverables**: `README.md`, `.gitignore`, and complete `docs/` suite (`PROJECT_OVERVIEW.md`, `ARCHITECTURE.md`, `IMPLEMENTATION_PLAN.md`, `DECISIONS.md`, `TASKS.md`, `TIMELINE.md`, `PROJECT_STATE.md`).
- **Verification Gate**: User reviews and explicitly approves remaining architectural/dependency decisions before Milestone 1 implementation.

---

## Milestone 1: Project Scaffolding, Security Layer & Live MCP Inspection
- **Concepts Taught**: Path canonicalization & symlink escape defense on Windows, MCP JSON-RPC over STDIO, capability inspection vs. assumptions, defensive tool wrapping.
- **Tasks**:
  - Set up Python 3.12 virtual environment (`.venv`) and pin Milestone 1 dependencies.
  - Build `app/core/path_guard.py` (approved root validation, Windows symlink/junction checks, system exclusions) and `app/core/audit_log.py`.
  - Build `app/mcp/client.py` to spawn `@modelcontextprotocol/server-filesystem` over STDIO, inspect live `list_tools()`, verify read-only filtering, and expose read tools safely.
  - Build `app/filesystem/local_ops.py` for missing operations (`copy_file`, Recycle Bin delete via `send2trash`, `open_file` via `os.startfile`) gated by `PathGuard` + `ApprovalGate`.
  - Create a small controlled `tests/fixtures/sample_corpus/` test folder (never touching real 400 GB folders yet).
- **Verification**: Automated pytest suite proving traversal/symlink escapes are blocked, read-only policy rejects mutations, and live MCP STDIO calls list/read inside the test fixture only.

---

## Milestone 2: Document Extraction & Persistent Incremental Indexing
- **Concepts Taught**: Streaming hashing, incremental state reconciliation (`size` + `mtime_ns` + `SHA-256`), format extraction edge cases, section-aware chunking, SQLite WAL & FTS5 BM25 indexing, checkpointed crash recovery.
- **Tasks**:
  - Design and migrate SQLite schema (`approved_roots`, `files`, `chunks`, `chunks_fts`, `indexing_runs`, `audit_log`).
  - Implement format extractors (`TXT/MD/Code`, `PyMuPDF` for PDF with page numbers + scanned PDF detection, `python-docx`, `python-pptx`, `openpyxl` read-only mode).
  - Implement section-aware chunker preserving file/page/slide/offset provenance.
  - Build incremental scanner with exclusion patterns, file-size limits, OneDrive cloud-placeholder checks, move detection via SHA-256, checkpointed batch commits, pause/resume flags, and failed-file retry records.
- **Verification**: Index test corpus -> verify FTS5 search results -> modify 1 file, rename 1 file, add 1 file, delete 1 file, simulate interrupted run -> verify incremental re-index handles all cases without reprocessing unchanged files.

---

## Milestone 3: Embeddings, Exact NumPy Vector Store & Hybrid Search + Reranking
- **Concepts Taught**: Dense text embeddings (`BAAI/bge-small-en-v1.5` + query instructions), exact cosine similarity via normalized dot products, atomic `.npy` persistence (`NumpyVectorStore` instead of FAISS), Reciprocal Rank Fusion (RRF), cross-encoder reranking latency vs. quality trade-offs.
- **Tasks**:
  - Build batched embedding generator (`SentenceTransformer` loading `BAAI/bge-small-en-v1.5` on RTX 5050 CUDA GPU with CPU fallback and VRAM-safe batch sizing).
  - Build persistent `NumpyVectorStore` (atomic `.npy` saves, chunk-ID lookup, `remove_ids` reconciliation on edits/deletes, `reconstruct` support; FAISS is not used due to Windows Application Control blocking unsigned `_swigfaiss.pyd`).
  - Implement Hybrid Retriever: FTS5 BM25 + `NumpyVectorStore` cosine search + RRF fusion + optional cross-encoder reranking + metadata filters (`ext`, `modified_after_ns`, `file_id`).
- **Verification**: Retrieval benchmark on test corpus verifying queries with *no matching filename or exact query words* rank the right semantic documents in top 3, returning snippets, scores, and page numbers.

---

## Milestone 4: Conversational Agent Orchestrator, Local LLM & Safe Opening
- **Concepts Taught**: Deterministic vs. LLM routing, conversational coreference (`"the second one"`), grounded RAG answers with citations, prompt-injection defense, OS file opening limits.
- **Tasks**:
  - Verify/set up local Ollama runtime and benchmark chosen lightweight model inside 8 GB VRAM budget.
  - Build `AgentOrchestrator` with `ConversationState` (`last_results` registry, active scope, pending approvals).
  - Implement query understanding, multi-document comparison synthesis (grounded strictly in retrieved chunks), MCP tool dispatch for directory/file exploration, and Windows document opening (`os.startfile` + in-app PDF page/snippet preview fallback).
- **Verification**: Multi-turn CLI chat test executing all 9 representative user prompts from the specification (search by concept, filter PDFs, recent files, follow-up *"open the second one"*, *"find section about..."*, compare 3 documents, and verify approval prompt fires before any move).

---

## Milestone 5: Duplicate Detection & Automatic Topic Organization
- **Concepts Taught**: Exact content deduplication vs. semantic similarity clustering, document-level embedding pooling, HDBSCAN density clustering vs. KMeans, LLM-assisted label generation without full-corpus LLM calls.
- **Tasks**:
  - Implement exact duplicate finder (grouping by `sha256` from SQLite + wasted space calculation).
  - Implement semantic near-duplicate finder (document-level cosine similarity + chunk-level overlap comparison showing matching sections).
  - Implement topic organization engine (HDBSCAN + KMeans fallback -> virtual collections in SQLite -> concise LLM topic naming from cluster keywords/representative snippets).
  - Implement previewed physical organization plan -> explicit approval -> MCP `create_directory`/`move_file` execution + audit log + index path update.
- **Verification**: Synthetic test corpus with exact renamed duplicates, near-duplicate edited drafts, and 3 distinct subject clusters -> verify detection accuracy, virtual topics, and safe reversible/approved move flow.

---

## Milestone 6: Initial Streamlit UI & Live Watchdog Sync
- **Concepts Taught**: Background worker threads, debounced OS filesystem watchers (`ReadDirectoryChangesW`), non-blocking UI progress updates, human-in-the-loop confirmation UX.
- **Tasks**:
  - Implement `watchdog` debounced listener + startup reconciliation service.
  - Build modular Streamlit UI (`app/ui/streamlit_app.py`) with pages/tabs: Chat Assistant, Folder & Index Manager (with pause/resume/failed-files view), Search Results & Document Previews, Duplicates & Similar Files, Virtual Topics & Approved Organization, and Approval Modal/Audit Log.
- **Verification**: End-to-end UI walkthrough: select folder, index with live progress, edit/create a file externally and see incremental update, query conversationally, inspect previews, approve/reject a proposed move.

---

## Milestone 7: Scale Readiness, Profiling & Controlled Rollout (~400 GB)
- **Concepts Taught**: Storage profiling before indexing, memory/VRAM budgeting under load, SQLite/NumPy scaling limits (`float32` vs `float16` block search), agent orchestration evaluation (plain Python vs. LangGraph).
- **Tasks**:
  - Build a fast read-only **Folder Inventory Profiler** (reports file counts, extension breakdown, total GB, huge files, cloud placeholders) before indexing any large user directory.
  - Tune exclusion lists, batch sizes, `float16` vector storage if chunk volume demands it, and memory caps.
  - Evaluate whether migrating `AgentOrchestrator` to LangGraph adds value for complex multi-step workflows.
  - Incrementally onboard larger user folders one directory at a time with monitoring.
- **Verification**: Profile a multi-gigabyte real folder cleanly within RAM (<3–4 GB Filemind RSS) and VRAM budgets, confirming crash/resume recovery and fast (<1s) search latency.

---

## Milestone 8: Native Windows Desktop UI (PySide6) — Future Phase
- **Objective**: Replace or complement the Streamlit prototype with a polished native Windows desktop app (`PySide6`) featuring system tray integration, native folder dialogs, embedded PDF/text preview panes, low idle RAM footprint, and responsive Qt worker threads.
- **Scope**: Planned only after Milestones 1–7 are proven stable.

---

## Estimated Effort Summary (Collaborative Learning Pace)

| Phase | Milestones | Focus | Estimated Effort |
|---|---|---|---|
| **Foundation** | M1–M2 | Security, MCP STDIO, extractors, SQLite+FTS5 incremental indexer | 2–3 focused sessions |
| **Core AI Search** | M3–M4 | `NumpyVectorStore`, hybrid RRF, reranker, Ollama agent & conversational memory | 2–3 focused sessions |
| **Intelligence & UI** | M5–M6 | Duplicates, HDBSCAN topics, watchdog, Streamlit MVP | 2–3 focused sessions |
| **Scale & Native App** | M7–M8 | 400 GB inventory/tuning + optional LangGraph + PySide6 desktop UI | 3–5 focused sessions |
