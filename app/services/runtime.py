"""Thread-safe, FastAPI-ready backend runtime service for FileMind."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Iterator, Literal, Sequence

import yaml

from app.agent.llm_client import OllamaClient
from app.agent.orchestrator import AgentOrchestrator, AgentResponse
from app.agent.state import ConversationState
from app.core.approval import (
    ApprovalDecision,
    ApprovalDeniedError,
    ApprovalGate,
    PendingAction,
    WriteScopes,
)
from app.core.audit_log import AuditEntry, AuditLogger
from app.core.config import FilemindConfig, IndexingConfig, load_config
from app.core.logging_config import configure_logging
from app.core.path_guard import PathGuard, PathSecurityError
from app.duplicate_detection.detector import ExactDuplicateReport, find_exact_duplicates
from app.filesystem.local_ops import LocalFilesystemOps, OpenDocumentResult
from app.filesystem.preview import DocumentPreview, parse_page_number, read_document_preview
from app.indexing.profiler import FolderProfileReport, FolderProfiler
from app.indexing.health_audit import FullHealthAudit, run_health_audit
from app.indexing.scanner import IncrementalIndexer, IndexingProgress
from app.indexing.store import FileRecord, IndexStats, IndexStore
from app.indexing.vector_sync import VectorIndexSynchronizer, VectorSyncReport
from app.indexing.watcher import LiveIndexWatcher
from app.mcp.client import FilesystemMCPClient
from app.retrieval.embeddings import CrossEncoderReranker, SentenceTransformerEmbedder
from app.retrieval.hybrid import HybridRetriever, HybridSearchResult
from app.retrieval.keyword import FTSKeywordSearcher
from app.retrieval.vector_store import NumpyVectorStore
from app.topic_organization.organizer import TopicOrganizationReport, TopicOrganizer

logger = logging.getLogger("filemind.runtime")


@dataclass
class IndexJobState:
    """Thread-safe snapshot of background indexing & vector sync state."""

    running: bool = False
    status: str = "idle"
    stage: str = "idle"
    started_at_epoch: float | None = None
    elapsed_seconds: float = 0.0
    files_total: int = 0
    files_scanned: int = 0
    files_indexed: int = 0
    files_skipped_unchanged: int = 0
    files_moved: int = 0
    files_deleted: int = 0
    files_failed: int = 0
    files_needs_ocr: int = 0
    files_timed_out: int = 0
    files_skipped_limit_or_cloud: int = 0
    current_path: str | None = None
    vectors_added: int = 0
    vectors_removed: int = 0
    total_vectors: int = 0
    last_error: str | None = None
    recent_logs: list[str] = field(default_factory=list)
    indexed_files_list: list[str] = field(default_factory=list)
    unchanged_files_list: list[str] = field(default_factory=list)
    skipped_files_list: list[str] = field(default_factory=list)
    failed_files_list: list[str] = field(default_factory=list)
    timed_out_files_list: list[str] = field(default_factory=list)
    remaining_files_list: list[str] = field(default_factory=list)


def persist_approved_roots(
    config_file: Path,
    *,
    approved_roots: Sequence[str],
) -> Path:
    """Persist approved_roots into gitignored local YAML while keeping read_only=true on disk."""
    existing: dict[str, object] = {}
    if config_file.exists():
        loaded = yaml.safe_load(config_file.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            existing = loaded

    existing["approved_roots"] = [str(r) for r in approved_roots]
    sec = dict(existing.get("security") or {}) if isinstance(existing.get("security"), dict) else {}
    # Always persist safe read-only startup posture; write mode must be activated per session.
    sec["read_only"] = True
    existing["security"] = sec

    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_text(yaml.safe_dump(existing, sort_keys=False), encoding="utf-8")
    return config_file


class FileMindRuntime:
    """UI-agnostic stateful backend coordinator powering FastAPI endpoints."""

    def __init__(
        self,
        cfg: FilemindConfig,
        *,
        local_config_path: Path | None = None,
        approved_roots_override: Sequence[str] | None = None,
        enforce_read_only_boot: bool = True,
    ) -> None:
        self.cfg = cfg
        self.local_config_path = local_config_path or (
            cfg.project_root / "config" / "local_settings.yaml"
        )
        configure_logging(cfg.resolve_storage_path(cfg.storage.logs_dir))

        self.index_lock = threading.RLock()
        self._job_lock = threading.Lock()
        self._state_cv = threading.Condition(self._job_lock)
        self._pause_event = threading.Event()
        self._job_thread: threading.Thread | None = None
        self._job_state = IndexJobState()
        self._log_ring: deque[str] = deque(maxlen=200)

        db_path = cfg.resolve_storage_path(cfg.storage.database_path)
        vec_dir = cfg.resolve_storage_path(cfg.storage.vector_store_dir)

        self.audit_logger = AuditLogger(db_path)
        initial_read_only = True if enforce_read_only_boot else cfg.security.read_only
        self.approval_gate = ApprovalGate(
            self.audit_logger,
            read_only=initial_read_only,
            write_scopes=WriteScopes(),
        )
        self.store = IndexStore(db_path)
        self.embedder = SentenceTransformerEmbedder(
            cfg.retrieval.embedding_model,
            dimension=cfg.retrieval.embedding_dim,
            batch_size=cfg.indexing.embed_batch_size,
        )
        self.vector_store = NumpyVectorStore(
            vec_dir,
            dimension=cfg.retrieval.embedding_dim,
            model_name=cfg.retrieval.embedding_model,
            dtype=cfg.retrieval.vector_dtype,
        )
        self.reranker = CrossEncoderReranker(cfg.retrieval.reranker_model)
        self.llm_client = OllamaClient(cfg.llm)

        initial_roots = list(
            approved_roots_override if approved_roots_override is not None else cfg.approved_roots
        )
        self.path_guard = PathGuard([])
        self.watcher: LiveIndexWatcher | None = None
        self._build_root_bound_components(initial_roots, read_only=initial_read_only)
        logger.info(
            "FileMindRuntime initialized (roots=%d, read_only=%s, vector_dtype=%s)",
            len(self.path_guard.approved_roots),
            self.approval_gate.read_only,
            cfg.retrieval.vector_dtype,
        )

    @classmethod
    def from_default_config(cls, *, enforce_read_only_boot: bool = True) -> "FileMindRuntime":
        cfg = load_config()
        return cls(cfg, enforce_read_only_boot=enforce_read_only_boot)

    def _append_log(self, message: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {message}"
        with self._job_lock:
            self._log_ring.append(line)
            self._job_state.recent_logs = list(self._log_ring)
            self._state_cv.notify_all()

    def _build_root_bound_components(
        self,
        roots: Sequence[str],
        *,
        read_only: bool,
    ) -> None:
        was_watching = self.watcher is not None and self.watcher.is_running
        if self.watcher is not None:
            self.watcher.stop()
            self.watcher = None

        self.path_guard = PathGuard(
            list(roots),
            blocked_dir_names=self.cfg.security.blocked_dir_names,
            blocked_open_extensions=self.cfg.security.blocked_open_extensions,
            allow_drive_roots=self.cfg.security.allow_drive_roots,
        )
        self.approval_gate.read_only = read_only
        self.local_ops = LocalFilesystemOps(
            self.path_guard, self.approval_gate, self.audit_logger
        )
        self.mcp_client = FilesystemMCPClient(
            self.path_guard,
            self.approval_gate,
            self.cfg.mcp,
            project_root=self.cfg.project_root,
        )
        self.indexer = IncrementalIndexer(
            self.store,
            self.path_guard,
            config=self.cfg.indexing,
            checkpoint_batch_size=self.cfg.indexing.checkpoint_batch_size,
        )
        self.syncer = VectorIndexSynchronizer(
            self.store, self.vector_store, self.embedder
        )
        self.retriever = HybridRetriever(
            self.store,
            FTSKeywordSearcher(self.store),
            self.vector_store,
            self.embedder,
            reranker=self.reranker,
            min_semantic_score=self.cfg.retrieval.min_semantic_score,
            min_rerank_score=self.cfg.retrieval.min_rerank_score,
        )
        self.topic_organizer = TopicOrganizer(
            self.store,
            self.vector_store,
            self.path_guard,
            llm_client=self.llm_client,
        )
        self.orchestrator = AgentOrchestrator(
            store=self.store,
            retriever=self.retriever,
            path_guard=self.path_guard,
            approval_gate=self.approval_gate,
            local_ops=self.local_ops,
            mcp_client=self.mcp_client,
            llm_client=self.llm_client,
            topic_organizer=self.topic_organizer,
            default_search_limit=self.cfg.retrieval.default_top_k,
            max_search_limit=self.cfg.retrieval.max_top_k,
            use_reranker=(
                self.cfg.retrieval.use_reranker
                or isinstance(self.embedder, SentenceTransformerEmbedder)
            ),
        )
        self.watcher = LiveIndexWatcher(
            self.path_guard,
            self.indexer,
            self.syncer,
            index_lock=self.index_lock,
        )
        if was_watching and self.path_guard.approved_roots:
            self.watcher.start()

    @property
    def approved_roots(self) -> tuple[Path, ...]:
        return self.path_guard.approved_roots

    @property
    def write_scopes(self) -> WriteScopes:
        return self.approval_gate.write_scopes or WriteScopes()

    @contextmanager
    def _explicit_confirmation(self, *, actor: str = "user", note: str) -> Iterator[None]:
        """Bind a deterministic one-shot approver strictly inside index_lock."""
        with self.index_lock:
            prev = self.approval_gate._approver
            self.approval_gate.set_approver(
                lambda _act: ApprovalDecision(approved=True, actor=actor, note=note)
            )
            try:
                yield
            finally:
                self.approval_gate.set_approver(prev)

    def configure_roots(
        self,
        roots: Sequence[str],
        *,
        persist: bool = True,
    ) -> tuple[Path, ...]:
        """Validate approved directories and rebuild root-bound components safely."""
        with self.index_lock:
            self._build_root_bound_components(roots, read_only=self.approval_gate.read_only)
            if persist:
                persist_approved_roots(
                    self.local_config_path,
                    approved_roots=[str(r) for r in self.path_guard.approved_roots],
                )
            self._append_log(f"Updated approved roots ({len(self.path_guard.approved_roots)} folder(s)).")
            return self.path_guard.approved_roots

    def update_indexing_config(
        self,
        *,
        per_file_timeout_seconds: float | None = None,
        max_data_blob_mb: int | None = None,
    ) -> IndexingConfig:
        """Update configurable runtime indexing limits without restarting the server."""
        with self.index_lock:
            cur = self.cfg.indexing
            new_timeout = (
                cur.per_file_timeout_seconds
                if per_file_timeout_seconds is None
                else max(0.0, float(per_file_timeout_seconds))
            )
            new_blob_mb = cur.max_data_blob_mb if max_data_blob_mb is None else max(0, int(max_data_blob_mb))
            new_idx = replace(
                cur,
                per_file_timeout_seconds=new_timeout,
                max_data_blob_mb=new_blob_mb,
            )
            self.cfg = replace(self.cfg, indexing=new_idx)
            self.indexer.config = new_idx
            self._append_log(
                f"Updated indexing settings (per_file_timeout={new_idx.per_file_timeout_seconds}s, "
                f"max_data_blob_mb={new_idx.max_data_blob_mb} MB)."
            )
            return new_idx

    def set_permissions(
        self,
        *,
        read_only: bool,
        scopes: WriteScopes | None = None,
        confirm_write_activation: bool = False,
        actor: str = "user",
    ) -> tuple[bool, WriteScopes]:
        """Switch between Read-Only and session-scoped Write Mode explicitly."""
        if not read_only and not confirm_write_activation:
            raise ValueError(
                "Activating Write Mode requires explicit confirmation (confirm_write_activation=true)."
            )

        with self.index_lock:
            new_scopes = WriteScopes() if read_only else (scopes or WriteScopes())
            self.approval_gate.read_only = read_only
            self.approval_gate.set_write_scopes(new_scopes)
            self.audit_logger.log_event(
                actor=actor,
                operation="policy:set_mode",
                source_path="session",
                approval_status="approved",
                outcome="success",
                details={
                    "read_only": read_only,
                    "scopes": {
                        "create_dir": new_scopes.create_dir,
                        "copy": new_scopes.copy,
                        "move": new_scopes.move,
                        "rename": new_scopes.rename,
                        "delete": new_scopes.delete,
                        "combine": new_scopes.combine,
                    },
                },
            )
            self._append_log(
                "Switched to READ-ONLY mode." if read_only else "Activated session WRITE MODE."
            )
            return self.approval_gate.read_only, new_scopes

    def start_indexing(
        self,
        *,
        background: bool = True,
        force_retry_failed: bool = False,
    ) -> IndexJobState:
        """Run incremental file scan + vector embedding sync in a background worker or inline."""
        if not self.path_guard.approved_roots:
            raise ValueError("Add at least one approved folder before starting indexing.")

        with self._job_lock:
            if self._job_state.running:
                return self._copy_job_state()
            self._pause_event.clear()
            now_epoch = time.time()
            t_mono = time.monotonic()
            self._log_ring.clear()
            self._job_state = IndexJobState(
                running=True,
                status="running",
                stage="discovering",
                started_at_epoch=now_epoch,
            )
            self._state_cv.notify_all()

        def run_job() -> None:
            self._append_log(
                f"Started indexing ({len(self.path_guard.approved_roots)} root(s), force_retry={force_retry_failed})."
            )
            last_logged_msg: list[str | None] = [None]

            def sync_prog_fields(prog: IndexingProgress, stage_override: str | None = None) -> None:
                self._job_state.stage = stage_override or prog.stage
                self._job_state.elapsed_seconds = round(time.monotonic() - t_mono, 2)
                self._job_state.files_total = prog.files_total
                self._job_state.files_scanned = prog.files_scanned
                self._job_state.files_indexed = prog.files_indexed
                self._job_state.files_skipped_unchanged = prog.files_skipped_unchanged
                self._job_state.files_moved = prog.files_moved
                self._job_state.files_deleted = prog.files_deleted
                self._job_state.files_failed = prog.files_failed
                self._job_state.files_needs_ocr = prog.files_needs_ocr
                self._job_state.files_timed_out = prog.files_timed_out
                self._job_state.files_skipped_limit_or_cloud = prog.files_skipped_limit_or_cloud
                self._job_state.current_path = prog.current_path
                self._job_state.indexed_files_list = list(prog.indexed_files_list)
                self._job_state.unchanged_files_list = list(prog.unchanged_files_list)
                self._job_state.skipped_files_list = list(prog.skipped_files_list)
                self._job_state.failed_files_list = list(prog.failed_files_list)
                self._job_state.timed_out_files_list = list(prog.timed_out_files_list)
                self._job_state.remaining_files_list = list(prog.remaining_files_list)

            def on_progress(prog: IndexingProgress) -> None:
                with self._job_lock:
                    sync_prog_fields(prog)
                    self._state_cv.notify_all()
                msg = prog.last_event_message
                if msg and msg != last_logged_msg[0] and not msg.startswith("Hashing "):
                    last_logged_msg[0] = msg
                    self._append_log(msg)

            def on_vector_progress(added_so_far: int, total_vecs: int) -> None:
                with self._job_lock:
                    self._job_state.stage = "syncing_vectors"
                    self._job_state.elapsed_seconds = round(time.monotonic() - t_mono, 2)
                    self._job_state.vectors_added = added_so_far
                    self._job_state.total_vectors = total_vecs
                    self._state_cv.notify_all()

            try:
                with self.index_lock:
                    prog = self.indexer.index_all(
                        pause_event=self._pause_event,
                        progress_callback=on_progress,
                        force_retry_failed=force_retry_failed,
                    )
                    with self._job_lock:
                        self._job_state.stage = "syncing_vectors"
                        self._job_state.elapsed_seconds = round(time.monotonic() - t_mono, 2)
                        self._state_cv.notify_all()
                    vec_rep: VectorSyncReport = self.syncer.sync(
                        batch_size=self.cfg.indexing.sync_batch_size,
                        save_every_batches=self.cfg.indexing.vector_save_interval_batches,
                        progress_callback=on_vector_progress,
                    )

                with self._job_lock:
                    self._job_state.running = False
                    self._job_state.status = prog.status
                    sync_prog_fields(prog, stage_override=prog.status)
                    self._job_state.vectors_added = vec_rep.vectors_added
                    self._job_state.vectors_removed = vec_rep.vectors_removed
                    self._job_state.total_vectors = vec_rep.total_vectors
                    self._state_cv.notify_all()
                self._append_log(
                    f"Indexing {prog.status} in {self._job_state.elapsed_seconds:.2f}s: "
                    f"indexed={prog.files_indexed}, timed_out={prog.files_timed_out}, "
                    f"failed={prog.files_failed}, vectors={vec_rep.total_vectors}."
                )
            except Exception as exc:
                logger.exception("Background indexing job failed")
                with self._job_lock:
                    self._job_state.running = False
                    self._job_state.status = "failed"
                    self._job_state.stage = "failed"
                    self._job_state.elapsed_seconds = round(time.monotonic() - t_mono, 2)
                    self._job_state.last_error = str(exc)
                    self._state_cv.notify_all()
                self._append_log(f"ERROR: {exc}")

        if not background:
            run_job()
            return self.get_index_snapshot()

        thread = threading.Thread(target=run_job, name="FileMindIndexerWorker", daemon=True)
        self._job_thread = thread
        thread.start()
        return self.get_index_snapshot()

    def pause_indexing(self) -> IndexJobState:
        self._pause_event.set()
        self._append_log("Pause requested by user.")
        return self.get_index_snapshot()

    def wait_for_indexing(self, timeout: float = 30.0) -> IndexJobState:
        if self._job_thread is not None:
            self._job_thread.join(timeout=timeout)
        return self.get_index_snapshot()

    def _copy_job_state(self) -> IndexJobState:
        return IndexJobState(
            **{
                k: list(v) if isinstance(v, list) else v
                for k, v in self._job_state.__dict__.items()
            }
        )

    def get_index_snapshot(self) -> IndexJobState:
        with self._job_lock:
            return self._copy_job_state()

    def wait_for_snapshot_change(self, timeout: float = 1.0) -> IndexJobState:
        with self._state_cv:
            self._state_cv.wait(timeout=timeout)
            return self._copy_job_state()

    def set_watcher_enabled(self, enabled: bool) -> bool:
        if self.watcher is None:
            return False
        if enabled:
            self.watcher.start()
            return self.watcher.is_running
        self.watcher.stop()
        return False

    def search(
        self,
        query: str,
        *,
        mode: Literal["hybrid", "keyword", "semantic"] = "hybrid",
        extensions: Sequence[str] | None = None,
        use_reranker: bool = False,
        limit: int = 20,
        offset: int = 0,
        min_score: float | None = None,
    ) -> tuple[list[HybridSearchResult], int]:
        """Run search with pagination support and return (page_items, total_found)."""
        fetch_cap = max(1, offset + limit)
        with self.index_lock:
            all_hits = self.retriever.search(
                query,
                mode=mode,
                extensions=extensions or None,
                use_reranker=use_reranker,
                limit=fetch_cap,
                min_semantic_score=min_score,
            )
        return all_hits[offset : offset + limit], len(all_hits)

    async def chat_async(self, user_text: str) -> AgentResponse:
        """Execute conversational agent turn asynchronously inside FastAPI event loop."""
        with self.index_lock:
            return await self.orchestrator.handle_message(user_text)

    def reset_chat(self) -> None:
        """Clear conversational follow-up state without touching files or index."""
        with self.index_lock:
            self.orchestrator.state = ConversationState()

    async def confirm_chat_action_async(self, *, approve: bool) -> AgentResponse:
        """Confirm or cancel pending chat mutation and reconcile index state."""
        keyword = "confirm" if approve else "cancel"
        with self.index_lock:
            resp = await self.orchestrator.handle_message(keyword)
            if approve and resp.intent in {"mutation_executed", "organization_executed"}:
                if self.path_guard.approved_roots:
                    self.indexer.index_all(notes="post_chat_mutation_reconcile")
                    self.syncer.sync(batch_size=self.cfg.indexing.sync_batch_size)
            return resp

    def preview_document(
        self,
        target: str | Path,
        *,
        section_label: str | None = None,
        max_chars: int = 2000,
    ) -> DocumentPreview:
        return read_document_preview(
            self.path_guard,
            target,
            section_label=section_label,
            max_chars=max_chars,
            extractors=self.indexer.extractors,
        )

    def open_document(
        self, target: str | Path, *, section_label: str | None = None
    ) -> OpenDocumentResult:
        page = parse_page_number(section_label)
        return self.local_ops.open_document(target, page=page, actor="user")

    def get_exact_duplicates(self) -> ExactDuplicateReport:
        """Return ONLY exact SHA-256 identical file groups (no semantic similarity)."""
        with self.index_lock:
            return find_exact_duplicates(self.store)

    def remove_all_exact_duplicates(
        self,
        *,
        keep_strategy: Literal["oldest", "newest", "shortest_path"] = "oldest",
        reason: str = (
            "User explicitly confirmed moving all redundant exact SHA-256 duplicates to Recycle Bin."
        ),
        confirm: bool = False,
    ) -> dict[str, Any]:
        """Keep one copy per SHA-256 duplicate group and safe-delete redundant copies to Recycle Bin."""
        if not confirm:
            raise ApprovalDeniedError("Removing all duplicates requires explicit confirm=true.")

        with self._explicit_confirmation(note=f"API remove_all_duplicates ({keep_strategy})"):
            if self.approval_gate.read_only:
                self.audit_logger.log_event(
                    actor="policy",
                    operation="local:safe_delete",
                    source_path="duplicates:all",
                    approval_status="denied_read_only",
                    outcome="blocked",
                    details={"reason": reason, "tool_source": "api"},
                )
                raise ApprovalDeniedError(
                    "Blocked 'local:safe_delete' because Filemind is in read-only mode."
                )
            if (
                self.approval_gate.write_scopes is not None
                and not self.approval_gate.write_scopes.allows_operation("local:safe_delete")
            ):
                self.audit_logger.log_event(
                    actor="policy",
                    operation="local:safe_delete",
                    source_path="duplicates:all",
                    approval_status="denied_scope",
                    outcome="blocked",
                    details={"reason": reason, "tool_source": "api"},
                )
                raise ApprovalDeniedError(
                    "Blocked 'local:safe_delete' because that permission scope is disabled in Write Mode."
                )

            report = find_exact_duplicates(self.store)
            kept_paths: list[str] = []
            removed_paths: list[str] = []
            reclaimed_bytes = 0
            failures: list[dict[str, str]] = []

            for group in report.groups:
                if len(group.files) <= 1:
                    continue
                if keep_strategy == "newest":
                    keep = min(group.files, key=lambda f: (-f.mtime_ns, len(f.path), f.path))
                elif keep_strategy == "shortest_path":
                    keep = min(group.files, key=lambda f: (len(f.path), f.mtime_ns, f.path))
                else:
                    keep = min(group.files, key=lambda f: (f.mtime_ns, len(f.path), f.path))

                keep_norm = os.path.normcase(keep.path)
                kept_paths.append(keep.path)
                for candidate in group.files:
                    if candidate.id == keep.id or os.path.normcase(candidate.path) == keep_norm:
                        continue
                    try:
                        deleted = self.local_ops.safe_delete(candidate.path, reason=reason)
                        removed_paths.append(str(deleted))
                        reclaimed_bytes += int(candidate.size_bytes)
                    except ApprovalDeniedError:
                        raise
                    except Exception as exc:
                        failures.append({"path": candidate.path, "error": str(exc)})

            if removed_paths:
                self.indexer.sync_paths(removed_paths, notes="api_remove_all_duplicates")
                self.syncer.sync(batch_size=self.cfg.indexing.sync_batch_size)
                self._append_log(
                    f"Moved {len(removed_paths)} exact duplicate copy/copies to Recycle Bin "
                    f"(kept {len(kept_paths)} primary file(s), reclaimed {reclaimed_bytes} bytes)."
                )

            return {
                "kept_paths": kept_paths,
                "removed_paths": removed_paths,
                "removed_count": len(removed_paths),
                "reclaimed_bytes": reclaimed_bytes,
                "failures": failures,
            }

    def discover_topics(
        self,
        *,
        method: Literal["auto", "hdbscan", "kmeans", "agglomerative"] = "auto",
        n_clusters: int | None = None,
        use_llm_naming: bool = True,
    ) -> TopicOrganizationReport:
        """Discover virtual topic clusters without modifying any original files on disk."""
        with self.index_lock:
            return self.topic_organizer.organize_virtually(
                method=method,
                n_clusters=n_clusters,
                use_llm_naming=use_llm_naming,
            )

    def preview_combine_documents(
        self,
        *,
        file_ids: Sequence[int],
        destination_path: str | Path,
        output_format: Literal["md", "docx", "txt", "pdf"] = "md",
    ) -> dict[str, Any]:
        """Validate selected files & destination path for user-controlled document combination."""
        if not file_ids:
            raise ValueError("Select at least one indexed document to combine.")
        validated_dst = self.path_guard.validate_path(
            destination_path,
            must_exist=False,
            allow_dir=False,
            allow_file=True,
            allow_root_itself=False,
        )
        records: list[FileRecord] = []
        for fid in file_ids:
            rec = self.store.get_file_by_id(int(fid))
            if rec is None or rec.status != "indexed":
                raise FileNotFoundError(f"Indexed file record #{fid} not found.")
            self.path_guard.validate_path(rec.path, must_exist=True, allow_dir=False, allow_file=True)
            records.append(rec)

        return {
            "destination_path": str(validated_dst),
            "output_format": output_format,
            "destination_exists": validated_dst.exists(),
            "source_files": [
                {"file_id": r.id, "filename": r.filename, "path": r.path, "size_bytes": r.size_bytes}
                for r in records
            ],
        }

    def execute_combine_documents(
        self,
        *,
        file_ids: Sequence[int],
        destination_path: str | Path,
        output_format: Literal["md", "docx", "txt", "pdf"] = "md",
        title: str = "Combined Topic Notes",
        overwrite: bool = False,
        confirm: bool = False,
    ) -> dict[str, Any]:
        """Generate a combined file only from explicit user selection, format, and confirmation."""
        if not confirm:
            raise ApprovalDeniedError("Combining documents requires explicit confirm=true.")

        manifest = self.preview_combine_documents(
            file_ids=file_ids,
            destination_path=destination_path,
            output_format=output_format,
        )
        validated_dst = Path(manifest["destination_path"])
        if validated_dst.exists() and not overwrite:
            raise FileExistsError(
                f"Destination already exists without overwrite=true: {validated_dst}"
            )

        action = PendingAction(
            operation="local:combine_documents",
            source_path=", ".join(f["path"] for f in manifest["source_files"]),
            destination_path=str(validated_dst),
            reason=f"Combine {len(file_ids)} documents as .{output_format}",
            tool_source="combine",
        )

        with self._explicit_confirmation(note=f"Combine UI/API ({output_format})"):
            decision = self.approval_gate.require_approval(action)
            try:
                sections: list[tuple[str, str]] = []
                for fid in file_ids:
                    rec = self.store.get_file_by_id(int(fid))
                    assert rec is not None
                    chunks = self.store.fetch_top_chunks_for_file(rec.id, limit=500)
                    body = "\n\n".join(ch.text for ch in chunks)
                    sections.append((rec.filename, body))

                validated_dst.parent.mkdir(parents=True, exist_ok=True)
                self._write_combined_output(validated_dst, output_format, title, sections)
                self.approval_gate.record_execution(action, decision, succeeded=True)
                self.indexer.sync_paths([validated_dst], notes="combined_document_created")
                self.syncer.sync(
                    batch_size=self.cfg.indexing.sync_batch_size,
                    save_every_batches=self.cfg.indexing.vector_save_interval_batches,
                )
                return {
                    "destination_path": str(validated_dst),
                    "output_format": output_format,
                    "files_combined": len(sections),
                    "bytes_written": validated_dst.stat().st_size,
                }
            except Exception as exc:
                self.approval_gate.record_execution(action, decision, succeeded=False, error=str(exc))
                raise

    @staticmethod
    def _write_combined_output(
        dest: Path,
        output_format: Literal["md", "docx", "txt", "pdf"],
        title: str,
        sections: Sequence[tuple[str, str]],
    ) -> None:
        if output_format == "md":
            parts = [f"# {title}\n"]
            for fname, body in sections:
                parts.append(f"\n## {fname}\n\n{body}\n")
            dest.write_text("\n".join(parts), encoding="utf-8")
            return

        if output_format == "txt":
            parts = [f"{title}\n{'=' * len(title)}\n"]
            for fname, body in sections:
                parts.append(f"\n--- {fname} ---\n\n{body}\n")
            dest.write_text("\n".join(parts), encoding="utf-8")
            return

        if output_format == "docx":
            import re
            import docx

            doc = docx.Document()
            doc.add_heading(re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", title), level=1)
            for fname, body in sections:
                doc.add_heading(re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", fname), level=2)
                for para in body.split("\n\n"):
                    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", para).strip()
                    if cleaned:
                        doc.add_paragraph(cleaned)
            doc.save(str(dest))
            return

        if output_format == "pdf":
            import html as html_lib
            import pymupdf

            blocks = [f"<h1>{html_lib.escape(title)}</h1>"]
            for fname, body in sections:
                blocks.append(f"<h2>{html_lib.escape(fname)}</h2>")
                for para in body.split("\n\n"):
                    cleaned = para.strip()
                    if cleaned:
                        blocks.append(f"<p>{html_lib.escape(cleaned).replace(chr(10), '<br/>')}</p>")
            story = pymupdf.Story(html="\n".join(blocks))
            writer = pymupdf.DocumentWriter(str(dest))
            mediabox = pymupdf.paper_rect("letter")
            where = mediabox + (36, 36, -36, -36)
            more = True
            while more:
                dev = writer.begin_page(mediabox)
                more, _ = story.place(where)
                story.draw(dev, None)
                writer.end_page()
            writer.close()
            return

        raise ValueError(f"Unsupported output format: {output_format}")

    async def execute_fs_operation_async(
        self,
        *,
        operation: Literal["create_directory", "copy_file", "move_file", "rename_file", "safe_delete"],
        source_path: str,
        destination_path: str | None = None,
        reason: str = "",
        confirm: bool = False,
    ) -> dict[str, Any]:
        """Execute an explicitly confirmed, scope-checked, PathGuard-validated FS operation."""
        if not confirm:
            raise ApprovalDeniedError("Filesystem operations require explicit confirm=true.")

        # Validate read-only and operation scope BEFORE launching any MCP subprocess.
        op_map = {
            "safe_delete": "local:safe_delete",
            "create_directory": "mcp:create_directory",
            "copy_file": "local:copy_file",
            "move_file": "mcp:move_file",
            "rename_file": "mcp:rename_file",
        }
        check_action = PendingAction(
            operation=op_map[operation],
            source_path=source_path,
            destination_path=destination_path,
            reason=reason,
            tool_source="api",
        )
        with self._explicit_confirmation(note=f"API {operation}"):
            self.approval_gate.require_approval(check_action)
            if operation == "safe_delete":
                deleted = self.local_ops.safe_delete(source_path, reason=reason)
                self.indexer.sync_paths([deleted], notes="api_safe_delete")
                self.syncer.sync(batch_size=self.cfg.indexing.sync_batch_size)
                return {"operation": operation, "source_path": str(deleted), "destination_path": None}

            if operation == "create_directory":
                validated = self.path_guard.validate_path(
                    source_path, must_exist=False, allow_dir=True, allow_file=False, allow_root_itself=False
                )
                async with self.mcp_client.session() as session:
                    await session.create_directory(validated, reason=reason)
                return {"operation": operation, "source_path": str(validated), "destination_path": None}

            if destination_path is None:
                raise ValueError(f"destination_path is required for {operation}.")

            if operation == "copy_file":
                copied = self.local_ops.copy_file(source_path, destination_path, reason=reason)
                self.indexer.sync_paths([copied], notes="api_copy_file")
                self.syncer.sync(batch_size=self.cfg.indexing.sync_batch_size)
                return {"operation": operation, "source_path": source_path, "destination_path": str(copied)}

            if operation in {"move_file", "rename_file"}:
                if operation == "rename_file":
                    src_resolved = self.path_guard.validate_path(
                        source_path, must_exist=True, allow_dir=True, allow_file=True, allow_root_itself=False
                    )
                    dst_resolved = self.path_guard.validate_path(
                        destination_path, must_exist=False, allow_dir=True, allow_file=True, allow_root_itself=False
                    )
                    if src_resolved.parent != dst_resolved.parent:
                        raise ValueError("rename_file requires source and destination in the same folder.")
                async with self.mcp_client.session() as session:
                    await session.move_file(
                        source_path,
                        destination_path,
                        reason=reason,
                        audit_operation="mcp:rename_file" if operation == "rename_file" else None,
                    )
                self.indexer.sync_paths([source_path, destination_path], notes=f"api_{operation}")
                self.syncer.sync(batch_size=self.cfg.indexing.sync_batch_size)
                return {
                    "operation": operation,
                    "source_path": source_path,
                    "destination_path": destination_path,
                }

        raise ValueError(f"Unsupported filesystem operation: {operation}")

    def get_stats(self) -> IndexStats:
        return self.store.get_stats()

    def profile_workspace(self) -> FolderProfileReport:
        return FolderProfiler(self.path_guard, config=self.cfg.indexing).profile(
            embedding_dim=self.cfg.retrieval.embedding_dim
        )

    def get_failed_files(self) -> list[FileRecord]:
        return self.store.get_failed_files()

    def get_audit_entries(self, limit: int = 50) -> list[AuditEntry]:
        return self.audit_logger.list_recent(limit=limit)

    def get_health_audit(self, *, include_drift: bool = True) -> FullHealthAudit:
        """Compute non-destructive index parity, disk drift, and host telemetry."""
        with self.index_lock:
            return run_health_audit(
                self.store,
                self.vector_store,
                self.path_guard,
                self.indexer.extractors,
                self.cfg,
                include_drift=include_drift,
            )

    def shutdown(self) -> None:
        self._pause_event.set()
        if self.watcher is not None:
            self.watcher.stop()
        if self._job_thread is not None and self._job_thread.is_alive():
            self._job_thread.join(timeout=3.0)
