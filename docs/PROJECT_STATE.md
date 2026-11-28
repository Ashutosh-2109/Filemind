# Project State Snapshot — Filemind

*Last Updated: 2026-11-29*

## Current Milestone
**Milestone 4: Conversational Agent, Local LLM & Document Opening** — **Complete & Verified** (28/28 pytest tests passing + live `bge-small-en-v1.5` & `qwen2.5:7b` RTX 5050 smoke test verified).

## Completed Functionality
- **Milestone 1 (Security, Audit & MCP)**: `PathGuard`, SQLite WAL `AuditLogger`, fail-closed `ApprovalGate`, STDIO `@modelcontextprotocol/server-filesystem@2.4.1` client, and `LocalFilesystemOps`.
- **Milestone 2 (Extraction, Incremental Indexing & FTS5 Keyword Search)**: Text/code, PDF (`pymupdf`), DOCX, PPTX, XLSX extractors, section-aware chunker, streaming SHA-256 + move detection + deletion reconciliation + pause/resume checkpoints, and safe FTS5 BM25 search.
- **Milestone 3 (CUDA Embeddings, Exact NumPy Vector Store & Hybrid RRF Search)**: `SentenceTransformerEmbedder` (`BAAI/bge-small-en-v1.5` on RTX 5050 CUDA), `NumpyVectorStore` (no FAISS), `VectorIndexSynchronizer`, and `HybridRetriever` with RRF + optional reranking.
- **Milestone 4 (Conversational Orchestrator, Ollama `qwen2.5:7b` & Safe Opening)**:
  - `app/agent/llm_client.py`: Loopback-only `OllamaClient` running `qwen2.5:7b` (`Q4_K_M`, `num_ctx=4096`) at ~32.9 tok/s within ~4.7 GB / 8 GB VRAM.
  - `app/agent/state.py` & `app/agent/orchestrator.py`: Multi-turn `ConversationState` (`last_results`, `active_file`, `pending_action`), deterministic ordinal open & section lookup, recency queries (`list_recent_files`), prompt-injection-fenced document comparison, MCP inspection, and explicit `confirm`/`cancel` mutation gates.
  - `app/filesystem/preview.py` & `app/agent/cli.py`: Exact PDF page/text previews (`read_document_preview`), honest OS launch verification (`navigated_to_page=False`), and interactive CLI (`python -m app.agent.cli`).

## Current Implementation Status
- **Environment**: `.venv` (Python 3.12.10, `torch 2.11.0+cu128`, `sentence-transformers 6.3.0`, `numpy 2.5.5`, `pymupdf`, Office libs, `mcp 2.3.0`), `Ollama 0.40.19` with `qwen2.5:7b` (`Q4_K_M`) pulled locally, repo-local `user.email` set to `ashutoshchandrakantpandey2@gmail.com`.
- **Not Yet Implemented (Upcoming Milestones)**: Exact & semantic duplicate detection + HDBSCAN/KMeans topic organization (M5); Streamlit UI & `watchdog` live sync (M6); 400 GB inventory profiler & scale tuning (M7); PySide6 desktop app (M8).

## Known Issues & Risks Notes
1. **Windows Application Control**: `faiss-cpu` remains unused (`ADR-004` uses `NumpyVectorStore`).
2. **VRAM Budget (`4.7 GB / 8.1 GB`)**: `qwen2.5:7b` (`Q4_K_M`) + `bge-small-en-v1.5` fit together inside 8 GB VRAM cleanly at `num_ctx=4096`; Ollama uses `keep_alive="5m"` to release VRAM when idle.
3. **Ollama Server Daemon**: When launching `app.agent.cli` on a fresh boot, ensure the Ollama desktop app or `ollama serve` is running (`127.0.0.1:11434`); otherwise Filemind gracefully falls back to retrieval-only mode.

## Next Recommended Task
Proceed to **Milestone 5**: Implement exact SHA-256 duplicate grouping, semantic near-duplicate similarity (doc-level & chunk-level overlapping sections), and HDBSCAN/KMeans virtual topic collections with optional `qwen2.5:7b` cluster labeling and approval-gated physical moves.
