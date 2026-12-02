# Filemind — Personal AI Knowledge Management & File Discovery Agent

> **Project Status:** Phase 2 Complete & Verified (Milestones 1–8) — **FastAPI** backend (`app/api/`, `app/services/runtime.py`) + **4-Module React Dashboard** (`frontend/`, served at `/` from `frontend/dist/`) with configurable `>5`-document over-fetch retrieval (`min_semantic_score=0.46`, offline-first `BAAI/bge-small-en-v1.5`), noise exclusions (`~$`, `.next`/`dist`/`build`, `>2 MB` CSV/HTML), periodic `.npy` checkpoints, spawned per-file timeouts, **Exact Duplicate Detection** (SHA-256), non-destructive **Topic Organization** + confirmed `.md`/`.docx`/`.txt`/`.pdf` combiner, extended **Health Audit** (disk drift + SQLite/FTS5 checks + `psutil`/CUDA telemetry), and **RapidOCR** CPU fallback OCR for scanned PDFs.

Filemind is a **local-first** AI-powered file discovery and knowledge management agent designed for Windows, built to search, understand, deduplicate, and organize a large personal file collection (~400 GB) **without uploading documents to external cloud services**.

---

## Core Capabilities (Planned)

1. **Hybrid Semantic & Keyword Search**: Combines exact/phrase matching (SQLite FTS5 + BM25) with semantic embedding search (`BAAI/bge-small-en-v1.5` + `NumpyVectorStore`, without FAISS) and optional cross-encoder reranking.
2. **Conversational Follow-Up Search**: Remembers recent search results so follow-up commands like *"Open the second one"* or *"Find the section about embeddings"* resolve accurately.
3. **Duplicate & Similar Document Detection**: Detects exact file duplicates via SHA-256 content hashes and semantically similar documents via document/chunk embedding similarity (never auto-deletes).
4. **Automatic Topic Organization**: Groups documents into virtual topic collections via embedding clustering (e.g., HDBSCAN / KMeans) with optional local LLM cluster naming; physical moves always require explicit user approval.
5. **Safe Document Opening & Navigation**: Opens approved files with the Windows default application and surfaces matching snippets/page locations with strict success verification.
6. **Persistent Incremental Indexing**: Checkpointed, pause/resume-capable indexing pipeline with file change detection (`size`, `mtime_ns`, `SHA-256`), exclusion rules, and live filesystem monitoring (`watchdog`).

---

## High-Level Architecture

Filemind uses a **Hybrid MCP + Custom Python Engine** architecture:

- **Filesystem Access Layer (MCP over STDIO)**: Uses `@modelcontextprotocol/server-filesystem` over STDIO for sandboxed, agent-driven directory inspection and approved organization, paired with a local policy-enforced operations wrapper for gaps (`copy`, Recycle Bin `delete`, OS `open`).
- **Custom Python Indexing & Retrieval Engine**: Directly scans approved folders in Python (avoiding IPC overhead on 400 GB), extracts text from PDF/DOCX/PPTX/XLSX/text files, chunks with provenance, and maintains persistent SQLite + FTS5 + atomic `.npy` vector indexes (`NumpyVectorStore`; FAISS is not used).
- **Agent Orchestration Layer**: Interprets natural-language requests, maintains conversational result context, routes to search/MCP/analysis tools, and blocks sensitive mutations behind explicit user approval.
- **User Interface**: Starts with a lightweight **Streamlit** interface (Milestone 6) before transitioning to a native Windows **PySide6** desktop app (Milestone 8).

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed component diagrams and data flows.

---

## Proposed Project Structure

```text
File System Agent/                 # Workspace root (Filemind)
├── app/
│   ├── core/                      # Shared config, PathGuard, AuditLogger, WriteScopes, noise filters
│   ├── mcp/                       # STDIO MCP client & tool policy filter
│   ├── filesystem/                # Safe local copy, Recycle Bin delete, OS open, previews
│   ├── document_processing/       # Extractors (PDF, DOCX, PPTX, XLSX, text), chunker, spawn timeout worker
│   ├── indexing/                  # Incremental scanner, SHA-256, checkpoints, watchdog, profiler
│   ├── retrieval/                 # SQLite FTS5, NumpyVectorStore (no FAISS), RRF fusion, reranker
│   ├── duplicate_detection/       # Exact SHA-256 hash groups & semantic similarity matching
│   ├── topic_organization/        # Clustering (HDBSCAN/KMeans), virtual topics & doc combiner
│   ├── agent/                     # Orchestrator, conversation memory, approval gate, Ollama client
│   ├── services/                  # FastAPI-facing runtime controller (`FileMindRuntime`)
│   ├── api/                       # FastAPI REST + SSE routers, Pydantic v2 schemas, OpenAPI app
│   └── ui/                        # Legacy v1.0 PySide6 desktop shell
├── frontend/                      # React + TypeScript + Vite 4-module UI + Settings/Indexing drawer
│   ├── src/                       # Chat, Exact Duplicate Detection, Topic Organization, Health Audit
│   └── dist/                      # Gitignored Vite bundle served cleanly by FastAPI at `/`
├── data/                          # Gitignored runtime state (SQLite DB, .npy vectors, logs)
├── config/                        # Default exclusion rules, size caps, user root configs
├── tests/                         # Unit, security, and integration tests
├── docs/                          # Project living documentation
├── .gitignore                     # Excludes .venv, runtime indexes, logs, local paths
├── requirements.txt               # Pinned dependencies (created after Milestone 1 approval)
└── README.md
```

---

## Documentation Index

| Document | Purpose |
|---|---|
| [docs/README.md](docs/README.md) | Documentation directory guide |
| [docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md) | Problem statement, goals, features, scope, and non-goals |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Hybrid MCP + Python engine design, security boundaries, and flows |
| [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) | Phased milestones (M0–M8), learning objectives, and verification gates |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Technical choices, alternatives, trade-offs, and pending approvals |
| [docs/TASKS.md](docs/TASKS.md) | Actionable task checklist across milestones |
| [docs/TIMELINE.md](docs/TIMELINE.md) | Chronological development log |
| [docs/PROJECT_STATE.md](docs/PROJECT_STATE.md) | Quick recovery snapshot of current progress and next steps |

---

## Setup & Verification (Milestone 3)

### Prerequisites
- **Python 3.12** (installed alongside existing system Pythons via `py -3.12`)
- **Node.js & npm** (for `@modelcontextprotocol/server-filesystem@2.4.1`)

### Environment Setup

```powershell
# 1. Create Python 3.12 virtual environment and install CUDA PyTorch (RTX 50-series)
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Install pinned local MCP filesystem server
npm install
```

### Configuration
Copy [config/settings.example.yaml](config/settings.example.yaml) to `config/local_settings.yaml` (gitignored) and add only explicit folders you wish to expose in `approved_roots`. Keep `security.read_only: true` unless testing approved modifications.

### Dry-Run Folder Inventory Profiler (Recommended Before Indexing Large Folders)

```powershell
.\.venv\Scripts\python.exe -m app.indexing.profiler --root "C:\path\to\folder"
```

### Running the FileMind FastAPI + React Web App

```powershell
# 1. Build the React frontend once (or after frontend changes)
Push-Location frontend; npm install; npm run build; Pop-Location

# 2. Launch FastAPI backend + React UI on a single local port
.\.venv\Scripts\python.exe -m app.api.run --host 127.0.0.1 --port 8000
# Dashboard UI:      http://127.0.0.1:8000/
# Interactive API:   http://127.0.0.1:8000/docs

# Optional frontend hot-reload dev mode (proxies /api -> 127.0.0.1:8000):
Push-Location frontend; npm run dev; Pop-Location
```

### Running the PySide6 Desktop UI (Legacy v1.0 Shell)

```powershell
.\.venv\Scripts\python.exe -m app.ui.desktop_app
```

### Running the Interactive CLI (Milestone 4)

```powershell
# Runs on tests/fixtures/sample_corpus by default if approved_roots is empty
.\.venv\Scripts\python.exe -m app.agent.cli

# Or point explicitly to one or more approved folders
.\.venv\Scripts\python.exe -m app.agent.cli --root "C:\path\to\your\study_folder"
```

### Running Tests

```powershell
# Backend, retrieval, security, MCP, OCR, and API integration tests
.\.venv\Scripts\python.exe -m pytest -v

# React UI component & workflow tests + production TypeScript build
Push-Location frontend; npm test; npm run build; Pop-Location
```

Tests run strictly against isolated temporary sandboxes (`.pytest_cache/tmp`) and the synthetic corpus in `tests/fixtures/sample_corpus/` without touching personal directories.
