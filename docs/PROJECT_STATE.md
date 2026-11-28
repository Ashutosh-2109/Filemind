# Project State Snapshot — Filemind

*Last Updated: 2026-11-28*

## Current Milestone
**Milestone 3: Embeddings, NumPy Vector Store & Hybrid Retrieval** — **Complete & Verified** (24/24 pytest tests passing, including real `BAAI/bge-small-en-v1.5` on RTX 5050 CUDA).

## Completed Functionality
- **Milestone 1 (Security, Audit & MCP)**: `PathGuard` (approved roots, Windows junction/symlink defense, system/executable blocks), SQLite WAL `AuditLogger`, fail-closed `ApprovalGate`, STDIO `@modelcontextprotocol/server-filesystem@2.4.1` client, and `LocalFilesystemOps` (`open_document`, `copy_file`, Recycle Bin `safe_delete`).
- **Milestone 2 (Extraction, Incremental Indexing & FTS5 Keyword Search)**: Extractors for text/code, PDF (`pymupdf`, `Page N` + `needs_ocr`), DOCX, PPTX, XLSX (`read_only=True`), section-aware chunker, streaming SHA-256 + move detection + deletion reconciliation + pause/resume checkpoints, and safe FTS5 BM25 keyword search.
- **Milestone 3 (CUDA Embeddings, Exact NumPy Vector Store & Hybrid RRF Search)**:
  - **Vector Store Choice (No FAISS)**: Replaced FAISS with `NumpyVectorStore` (`app/retrieval/vector_store.py`) using atomic `.npy` persistence, `int64` chunk IDs, `remove_ids`, and `reconstruct(chunk_id)` after Windows Application Control blocked `faiss-cpu` (`_swigfaiss.pyd`).
  - `app/retrieval/embeddings.py`: Lazy-loading `SentenceTransformerEmbedder` (`BAAI/bge-small-en-v1.5` on `NVIDIA GeForce RTX 5050 Laptop GPU` via `torch 2.11.0+cu128`) and optional `CrossEncoderReranker`.
  - `app/indexing/vector_sync.py`: Crash-safe `VectorIndexSynchronizer` syncing SQLite `vector_tombstones` and unembedded chunks (`embedded = 0`).
  - `app/retrieval/hybrid.py`: `HybridRetriever` combining FTS5 BM25 + `NumpyVectorStore` cosine similarity via Reciprocal Rank Fusion (RRF), metadata filters, optional reranking, and file-level grouping.

## Current Implementation Status
- **Environment**: `.venv` (Python 3.12.10) with `torch 2.11.0+cu128` (CUDA active on RTX 5050), `sentence-transformers 6.3.0`, `numpy 2.5.5`, `pymupdf`, Office libs, `mcp 2.3.0`; `faiss-cpu` removed/unused.
- **Not Yet Implemented (Upcoming Milestones)**: Ollama local LLM + `AgentOrchestrator` + conversational follow-ups + verified OS opening (M4); duplicate & similarity detection + HDBSCAN topic clustering (M5); Streamlit UI & `watchdog` (M6).

## Known Issues & Risks Notes
1. **Windows Application Control & Unsigned Wheels**: `faiss-cpu` was blocked; prefer signed/pure-Python/already-verified packages (`numpy`, `torch`, `scikit-learn`) going forward.
2. **Windows `%TEMP%` under `AppData\Local\Temp`**: `pytest.ini` configures `--basetemp=.pytest_cache/tmp` so temp test sandboxes stay outside `AppData`.
3. **Ollama Not Yet Installed**: Needed before Milestone 4 (3B vs. 7B Q4 model decision open in `DECISIONS.md`).

## Next Recommended Task
Proceed to **Milestone 4**: Choose/verify the Ollama model (`qwen2.5:3b` vs. `qwen2.5:7b-instruct` Q4 for 8 GB VRAM), build `AgentOrchestrator` with `ConversationState` (`last_results` coreference), grounded comparison, approval gating, and verified Windows document opening.
