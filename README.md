# Filemind — Personal AI Knowledge Management & File Discovery Agent

> **Project Status:** Milestone 0 — Architecture, Environment Audit & Planning Complete (Project renamed to **Filemind**; awaiting final confirmation of remaining open decisions before starting Milestone 1 implementation).

**Filemind** is a **local-first** AI-powered file discovery and knowledge management agent designed for Windows, built to search, understand, deduplicate, and organize a large personal file collection (~400 GB) **without uploading documents to external cloud services**.

---

## Core Capabilities (Planned)

1. **Hybrid Semantic & Keyword Search**: Combines exact/phrase matching (SQLite FTS5 + BM25) with semantic embedding search (`BAAI/bge-small-en-v1.5` + FAISS) and optional cross-encoder reranking.
2. **Conversational Follow-Up Search**: Remembers recent search results so follow-up commands like *"Open the second one"* or *"Find the section about embeddings"* resolve accurately.
3. **Duplicate & Similar Document Detection**: Detects exact file duplicates via SHA-256 content hashes and semantically similar documents via document/chunk embedding similarity (never auto-deletes).
4. **Automatic Topic Organization**: Groups documents into virtual topic collections via embedding clustering (e.g., HDBSCAN / KMeans) with optional local LLM cluster naming; physical moves always require explicit user approval.
5. **Safe Document Opening & Navigation**: Opens approved files with the Windows default application and surfaces matching snippets/page locations with strict success verification.
6. **Persistent Incremental Indexing**: Checkpointed, pause/resume-capable indexing pipeline with file change detection (`size`, `mtime_ns`, `SHA-256`), exclusion rules, and live filesystem monitoring (`watchdog`).

---

## High-Level Architecture

Filemind uses a **Hybrid MCP + Custom Python Engine** architecture:

- **Filesystem Access Layer (MCP over STDIO)**: Uses `@modelcontextprotocol/server-filesystem` over STDIO for sandboxed, agent-driven directory inspection and approved organization, paired with a local policy-enforced operations wrapper for gaps (`copy`, Recycle Bin `delete`, OS `open`).
- **Custom Python Indexing & Retrieval Engine**: Directly scans approved folders in Python (avoiding IPC overhead on 400 GB), extracts text from PDF/DOCX/PPTX/XLSX/text files, chunks with provenance, and maintains persistent SQLite + FTS5 + FAISS indexes.
- **Agent Orchestration Layer**: Interprets natural-language requests, maintains conversational result context, routes to search/MCP/analysis tools, and blocks sensitive mutations behind explicit user approval.
- **User Interface**: Starts with a lightweight **Streamlit** interface (Milestone 6) before transitioning to a native Windows **PySide6** desktop app (Milestone 8).

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed component diagrams and data flows.

---

## Proposed Project Structure

```text
File System Agent/                 # Workspace root (Filemind)
├── app/
│   ├── core/                      # Shared config, PathGuard security, AuditLogger
│   ├── mcp/                       # STDIO MCP client & tool policy filter
│   ├── filesystem/                # Safe local copy, Recycle Bin delete, OS open
│   ├── document_processing/       # Format extractors (PDF, DOCX, PPTX, XLSX, text) & chunker
│   ├── indexing/                  # Incremental scanner, SHA-256, checkpoints, watchdog
│   ├── retrieval/                 # SQLite FTS5, FAISS IDMap2, RRF fusion, reranker
│   ├── duplicate_detection/       # Exact hash groups & semantic similarity matching
│   ├── topic_organization/        # Clustering (HDBSCAN/KMeans) & virtual collections
│   ├── agent/                     # Orchestrator, conversation memory, approval gate, Ollama client
│   └── ui/                        # Streamlit MVP (M6) -> PySide6 desktop UI (M8)
├── data/                          # Gitignored runtime state (SQLite DB, FAISS index, logs)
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

## Setup & Usage

> **Note:** Implementation has not started yet. No project dependencies have been installed into a virtual environment, and no application code has been written. Setup commands and runtime instructions will be populated here starting in **Milestone 1** once Milestone 1 approval is granted.
