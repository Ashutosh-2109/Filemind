"""Configuration loader and typed settings dataclasses for Filemind."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from app.core.exclusions import DEFAULT_DATA_BLOB_EXTENSIONS
from app.core.path_guard import (
    DEFAULT_BLOCKED_DIR_NAMES,
    DEFAULT_BLOCKED_OPEN_EXTENSIONS,
)


def default_project_root() -> Path:
    """Return the repository root directory derived from this module's path."""
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class SecurityConfig:
    """Security policy defaults; read-only is enforced unless explicitly changed."""

    read_only: bool = True
    allow_drive_roots: bool = False
    blocked_dir_names: tuple[str, ...] = tuple(sorted(DEFAULT_BLOCKED_DIR_NAMES))
    blocked_open_extensions: tuple[str, ...] = tuple(sorted(DEFAULT_BLOCKED_OPEN_EXTENSIONS))


@dataclass(frozen=True)
class StorageConfig:
    """Local disk locations for SQLite database, vector index, and logs."""

    database_path: Path = Path("data/filemind.db")
    vector_store_dir: Path = Path("data/vector_store")
    logs_dir: Path = Path("data/logs")


@dataclass(frozen=True)
class IndexingConfig:
    """Resource-bounded indexing limits, noise caps, timeouts, and chunking parameters."""

    max_file_size_mb: int = 100
    max_data_blob_mb: int = 2
    data_blob_extensions: tuple[str, ...] = DEFAULT_DATA_BLOB_EXTENSIONS
    skip_cloud_placeholders: bool = True
    chunk_size_chars: int = 1600
    chunk_overlap_chars: int = 200
    checkpoint_batch_size: int = 20
    embed_batch_size: int = 32
    sync_batch_size: int = 64
    vector_save_interval_batches: int = 16
    per_file_timeout_seconds: float = 30.0
    enable_ocr_fallback: bool = True
    ocr_dpi: int = 150
    ocr_max_pages: int = 40


@dataclass(frozen=True)
class RetrievalConfig:
    """Embedding, vector storage precision, result limits, and reranking settings."""

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    vector_dtype: Literal["float32", "float16"] = "float32"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    use_reranker: bool = False
    default_top_k: int = 20
    max_top_k: int = 100
    min_semantic_score: float = 0.46
    min_rerank_score: float | None = None


@dataclass(frozen=True)
class LLMConfig:
    """Local Ollama LLM runtime settings."""

    provider: str = "ollama"
    base_url: str = "http://127.0.0.1:11434"
    model: str = "qwen2.5:7b"
    timeout_seconds: float = 120.0
    temperature: float = 0.2
    num_ctx: int = 4096
    keep_alive: str = "5m"


@dataclass(frozen=True)
class MCPConfig:
    """STDIO MCP server startup configuration."""

    command: str = "npx"
    args: tuple[str, ...] = ("-y", "@modelcontextprotocol/server-filesystem@2.4.1")
    startup_timeout_seconds: float = 20.0
    prefer_local_node_install: bool = True


@dataclass(frozen=True)
class FilemindConfig:
    """Top-level Filemind configuration."""

    project_name: str = "Filemind"
    project_root: Path = field(default_factory=default_project_root)
    approved_roots: tuple[str, ...] = ()
    security: SecurityConfig = field(default_factory=SecurityConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    indexing: IndexingConfig = field(default_factory=IndexingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    mcp: MCPConfig = field(default_factory=MCPConfig)

    def resolve_storage_path(self, relative_or_abs: Path) -> Path:
        """Resolve storage paths relative to project_root when not already absolute."""
        if relative_or_abs.is_absolute():
            return relative_or_abs
        return (self.project_root / relative_or_abs).resolve()


def _resolve_config_file(project_root: Path, config_path: Path | str | None) -> Path | None:
    if config_path is not None:
        return Path(config_path)
    for candidate in (
        project_root / "config" / "local_settings.yaml",
        project_root / "config" / "settings.example.yaml",
    ):
        if candidate.exists():
            return candidate
    return None


def load_config(
    config_path: Path | str | None = None,
    *,
    project_root: Path | None = None,
) -> FilemindConfig:
    """Load FilemindConfig from YAML, falling back cleanly to safe defaults."""
    root = (project_root or default_project_root()).resolve()
    resolved_file = _resolve_config_file(root, config_path)
    raw: dict[str, Any] = {}
    if resolved_file is not None and resolved_file.exists():
        loaded = yaml.safe_load(resolved_file.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw = loaded

    sec_raw = raw.get("security") or {}
    storage_raw = raw.get("storage") or {}
    idx_raw = raw.get("indexing") or {}
    ret_raw = raw.get("retrieval") or {}
    llm_raw = raw.get("llm") or {}
    mcp_raw = raw.get("mcp") or {}

    raw_rerank_min = ret_raw.get("min_rerank_score")
    min_rerank_score = float(raw_rerank_min) if raw_rerank_min is not None else None

    return FilemindConfig(
        project_name=str(raw.get("project_name", "Filemind")),
        project_root=root,
        approved_roots=tuple(str(p) for p in (raw.get("approved_roots") or ())),
        security=SecurityConfig(
            read_only=bool(sec_raw.get("read_only", True)),
            allow_drive_roots=bool(sec_raw.get("allow_drive_roots", False)),
            blocked_dir_names=tuple(
                sec_raw.get("blocked_dir_names") or sorted(DEFAULT_BLOCKED_DIR_NAMES)
            ),
            blocked_open_extensions=tuple(
                sec_raw.get("blocked_open_extensions") or sorted(DEFAULT_BLOCKED_OPEN_EXTENSIONS)
            ),
        ),
        storage=StorageConfig(
            database_path=Path(storage_raw.get("database_path", "data/filemind.db")),
            vector_store_dir=Path(storage_raw.get("vector_store_dir", "data/vector_store")),
            logs_dir=Path(storage_raw.get("logs_dir", "data/logs")),
        ),
        indexing=IndexingConfig(
            max_file_size_mb=int(idx_raw.get("max_file_size_mb", 100)),
            max_data_blob_mb=int(idx_raw.get("max_data_blob_mb", 2)),
            data_blob_extensions=tuple(
                idx_raw.get("data_blob_extensions") or DEFAULT_DATA_BLOB_EXTENSIONS
            ),
            skip_cloud_placeholders=bool(idx_raw.get("skip_cloud_placeholders", True)),
            chunk_size_chars=int(idx_raw.get("chunk_size_chars", 1600)),
            chunk_overlap_chars=int(idx_raw.get("chunk_overlap_chars", 200)),
            checkpoint_batch_size=int(idx_raw.get("checkpoint_batch_size", 20)),
            embed_batch_size=int(idx_raw.get("embed_batch_size", 32)),
            sync_batch_size=int(idx_raw.get("sync_batch_size", 64)),
            vector_save_interval_batches=int(idx_raw.get("vector_save_interval_batches", 16)),
            per_file_timeout_seconds=float(idx_raw.get("per_file_timeout_seconds", 30.0)),
            enable_ocr_fallback=bool(idx_raw.get("enable_ocr_fallback", True)),
            ocr_dpi=int(idx_raw.get("ocr_dpi", 150)),
            ocr_max_pages=int(idx_raw.get("ocr_max_pages", 40)),
        ),
        retrieval=RetrievalConfig(
            embedding_model=str(ret_raw.get("embedding_model", "BAAI/bge-small-en-v1.5")),
            embedding_dim=int(ret_raw.get("embedding_dim", 384)),
            vector_dtype="float16" if str(ret_raw.get("vector_dtype", "float32")).lower() == "float16" else "float32",
            reranker_model=str(ret_raw.get("reranker_model", "cross-encoder/ms-marco-MiniLM-L-6-v2")),
            use_reranker=bool(ret_raw.get("use_reranker", False)),
            default_top_k=int(ret_raw.get("default_top_k", 20)),
            max_top_k=int(ret_raw.get("max_top_k", 100)),
            min_semantic_score=float(ret_raw.get("min_semantic_score", 0.46)),
            min_rerank_score=min_rerank_score,
        ),
        llm=LLMConfig(
            provider=str(llm_raw.get("provider", "ollama")),
            base_url=str(llm_raw.get("base_url", "http://127.0.0.1:11434")),
            model=str(llm_raw.get("model", "qwen2.5:7b")),
            timeout_seconds=float(llm_raw.get("timeout_seconds", 120.0)),
            temperature=float(llm_raw.get("temperature", 0.2)),
            num_ctx=int(llm_raw.get("num_ctx", 4096)),
            keep_alive=str(llm_raw.get("keep_alive", "5m")),
        ),
        mcp=MCPConfig(
            command=str(mcp_raw.get("command", "npx")),
            args=tuple(
                str(a)
                for a in (mcp_raw.get("args") or ("-y", "@modelcontextprotocol/server-filesystem@2.4.1"))
            ),
            startup_timeout_seconds=float(mcp_raw.get("startup_timeout_seconds", 20.0)),
            prefer_local_node_install=bool(mcp_raw.get("prefer_local_node_install", True)),
        ),
    )
