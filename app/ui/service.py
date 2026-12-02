"""Testable UI service layer coordinating Filemind runtime state, background indexing, and approvals."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import yaml

from app.agent.llm_client import OllamaClient
from app.agent.orchestrator import AgentOrchestrator, AgentResponse
from app.core.approval import ApprovalDecision, ApprovalGate
from app.core.audit_log import AuditEntry, AuditLogger
from app.core.config import FilemindConfig, load_config
from app.core.path_guard import PathGuard
from app.duplicate_detection.detector import (
    ExactDuplicateReport,
    SimilarDocumentPair,
    find_exact_duplicates,
    find_similar_documents,
)
from app.filesystem.local_ops import LocalFilesystemOps, OpenDocumentResult
from app.filesystem.preview import DocumentPreview, parse_page_number, read_document_preview
from app.indexing.profiler import FolderProfileReport, FolderProfiler
from app.indexing.scanner import IncrementalIndexer, IndexingProgress
from app.indexing.store import FileRecord, IndexStats, IndexStore
from app.indexing.vector_sync import VectorIndexSynchronizer, VectorSyncReport
from app.indexing.watcher import LiveIndexWatcher
from app.mcp.client import FilesystemMCPClient
from app.retrieval.embeddings import CrossEncoderReranker, SentenceTransformerEmbedder
from app.retrieval.hybrid import HybridRetriever, HybridSearchResult
from app.retrieval.keyword import FTSKeywordSearcher
from app.retrieval.vector_store import NumpyVectorStore
from app.topic_organization.organizer import (
    OrganizationExecutionResult,
    OrganizationPlan,
    TopicOrganizationReport,
    TopicOrganizer,
)


@dataclass
class IndexJobSnapshot:
    """Thread-safe snapshot of background indexing & vector sync status for UI polling."""

    running: bool = False
    status: str = "idle"
    files_scanned: int = 0
    files_indexed: int = 0
    files_skipped_unchanged: int = 0
    files_moved: int = 0
    files_deleted: int = 0
    files_failed: int = 0
    files_needs_ocr: int = 0
    current_path: str | None = None
    vectors_added: int = 0
    vectors_removed: int = 0
    total_vectors: int = 0
    last_error: str | None = None


def persist_workspace_settings(
    config_file: Path,
    *,
    approved_roots: Sequence[str],
    read_only: bool,
) -> Path:
    """Persist approved_roots and read_only setting into gitignored local YAML config."""
    existing: dict[str, object] = {}
    if config_file.exists():
        loaded = yaml.safe_load(config_file.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            existing = loaded

    existing["approved_roots"] = [str(r) for r in approved_roots]
    sec = dict(existing.get("security") or {}) if isinstance(existing.get("security"), dict) else {}
    sec["read_only"] = bool(read_only)
    existing["security"] = sec

    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_text(yaml.safe_dump(existing, sort_keys=False), encoding="utf-8")
    return config_file


class WorkspaceService:
    """Stateful controller backing Streamlit (M6) and future PySide6 (M8) interfaces."""

    def __init__(
        self,
        cfg: FilemindConfig,
        *,
        local_config_path: Path | None = None,
        approved_roots_override: Sequence[str] | None = None,
    ) -> None:
        self.cfg = cfg
        self.local_config_path = local_config_path or (
            cfg.project_root / "config" / "local_settings.yaml"
        )
        self.index_lock = threading.RLock()
        self._job_lock = threading.Lock()
        self._pause_event = threading.Event()
        self._job_thread: threading.Thread | None = None
        self._job_snapshot = IndexJobSnapshot()

        db_path = cfg.resolve_storage_path(cfg.storage.database_path)
        vec_dir = cfg.resolve_storage_path(cfg.storage.vector_store_dir)

        self.audit_logger = AuditLogger(db_path)
        self.approval_gate = ApprovalGate(self.audit_logger, read_only=cfg.security.read_only)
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
        self._build_root_bound_components(initial_roots, read_only=cfg.security.read_only)

    @classmethod
    def from_default_config(cls) -> "WorkspaceService":
        cfg = load_config()
        return cls(cfg)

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

    def configure_workspace(
        self,
        roots: Sequence[str],
        *,
        read_only: bool,
        persist: bool = True,
    ) -> tuple[Path, ...]:
        """Validate and activate updated approved folders and read-only policy."""
        self._build_root_bound_components(roots, read_only=read_only)
        if persist:
            persist_workspace_settings(
                self.local_config_path,
                approved_roots=[str(r) for r in self.path_guard.approved_roots],
                read_only=read_only,
            )
        return self.path_guard.approved_roots

    def set_read_only(self, read_only: bool, *, persist: bool = True) -> None:
        self.configure_workspace(
            [str(r) for r in self.path_guard.approved_roots],
            read_only=read_only,
            persist=persist,
        )

    def start_indexing(self, *, background: bool = True, force_retry_failed: bool = False) -> IndexJobSnapshot:
        """Run incremental file scan + vector embedding sync (in background thread or inline)."""
        if not self.path_guard.approved_roots:
            raise ValueError("Add at least one approved folder before starting indexing.")

        with self._job_lock:
            if self._job_snapshot.running:
                return IndexJobSnapshot(**self._job_snapshot.__dict__)
            self._pause_event.clear()
            self._job_snapshot = IndexJobSnapshot(running=True, status="running")

        def run_job() -> None:
            def on_progress(prog: IndexingProgress) -> None:
                with self._job_lock:
                    self._job_snapshot.files_scanned = prog.files_scanned
                    self._job_snapshot.files_indexed = prog.files_indexed
                    self._job_snapshot.files_skipped_unchanged = prog.files_skipped_unchanged
                    self._job_snapshot.files_moved = prog.files_moved
                    self._job_snapshot.files_deleted = prog.files_deleted
                    self._job_snapshot.files_failed = prog.files_failed
                    self._job_snapshot.files_needs_ocr = prog.files_needs_ocr
                    self._job_snapshot.current_path = prog.current_path

            try:
                with self.index_lock:
                    prog = self.indexer.index_all(
                        pause_event=self._pause_event,
                        progress_callback=on_progress,
                        force_retry_failed=force_retry_failed,
                    )
                    vec_rep: VectorSyncReport = self.syncer.sync(
                        batch_size=self.cfg.indexing.sync_batch_size,
                        save_every_batches=self.cfg.indexing.vector_save_interval_batches,
                    )

                with self._job_lock:
                    self._job_snapshot.running = False
                    self._job_snapshot.status = prog.status
                    self._job_snapshot.files_scanned = prog.files_scanned
                    self._job_snapshot.files_indexed = prog.files_indexed
                    self._job_snapshot.files_skipped_unchanged = prog.files_skipped_unchanged
                    self._job_snapshot.files_moved = prog.files_moved
                    self._job_snapshot.files_deleted = prog.files_deleted
                    self._job_snapshot.files_failed = prog.files_failed
                    self._job_snapshot.files_needs_ocr = prog.files_needs_ocr
                    self._job_snapshot.current_path = prog.current_path
                    self._job_snapshot.vectors_added = vec_rep.vectors_added
                    self._job_snapshot.vectors_removed = vec_rep.vectors_removed
                    self._job_snapshot.total_vectors = vec_rep.total_vectors
            except Exception as exc:
                with self._job_lock:
                    self._job_snapshot.running = False
                    self._job_snapshot.status = "failed"
                    self._job_snapshot.last_error = str(exc)

        if not background:
            run_job()
            return self.get_index_snapshot()

        thread = threading.Thread(target=run_job, name="FilemindIndexerJob", daemon=True)
        self._job_thread = thread
        thread.start()
        return self.get_index_snapshot()

    def pause_indexing(self) -> None:
        self._pause_event.set()

    def wait_for_indexing(self, timeout: float = 30.0) -> IndexJobSnapshot:
        if self._job_thread is not None:
            self._job_thread.join(timeout=timeout)
        return self.get_index_snapshot()

    def get_index_snapshot(self) -> IndexJobSnapshot:
        with self._job_lock:
            return IndexJobSnapshot(**self._job_snapshot.__dict__)

    def set_watcher_enabled(self, enabled: bool) -> bool:
        if self.watcher is None:
            return False
        if enabled:
            self.watcher.start()
            return self.watcher.is_running
        self.watcher.stop()
        return False

    def chat(self, user_text: str) -> AgentResponse:
        with self.index_lock:
            return self.orchestrator.handle_message_sync(user_text)

    def search(
        self,
        query: str,
        *,
        mode: Literal["hybrid", "keyword", "semantic"] = "hybrid",
        extensions: Sequence[str] | None = None,
        use_reranker: bool = False,
        limit: int = 10,
    ) -> list[HybridSearchResult]:
        with self.index_lock:
            return self.retriever.search(
                query,
                mode=mode,
                extensions=extensions or None,
                use_reranker=use_reranker,
                limit=limit,
            )

    def preview_document(
        self, target: str | Path, *, section_label: str | None = None
    ) -> DocumentPreview:
        return read_document_preview(self.path_guard, target, section_label=section_label)

    def open_document(
        self, target: str | Path, *, section_label: str | None = None
    ) -> OpenDocumentResult:
        page = parse_page_number(section_label)
        return self.local_ops.open_document(target, page=page, actor="user")

    def get_duplicates(self) -> tuple[ExactDuplicateReport, list[SimilarDocumentPair]]:
        with self.index_lock:
            exact = find_exact_duplicates(self.store)
            similar = find_similar_documents(self.store, self.vector_store)
            return exact, similar

    def safe_delete_with_confirmation(self, target: str | Path, *, reason: str) -> Path:
        """Move an approved file to Windows Recycle Bin after explicit UI confirmation."""
        prev = self.approval_gate._approver
        self.approval_gate.set_approver(
            lambda _act: ApprovalDecision(approved=True, actor="user", note="Confirmed in UI")
        )
        try:
            with self.index_lock:
                deleted = self.local_ops.safe_delete(target, reason=reason)
                self.indexer.sync_paths([deleted], notes="ui_safe_delete")
                self.syncer.sync()
                return deleted
        finally:
            self.approval_gate.set_approver(prev)

    def build_virtual_topics(
        self,
        *,
        method: Literal["auto", "hdbscan", "kmeans", "agglomerative"] = "auto",
        n_clusters: int | None = None,
        use_llm_naming: bool = True,
    ) -> TopicOrganizationReport:
        with self.index_lock:
            return self.topic_organizer.organize_virtually(
                method=method,
                n_clusters=n_clusters,
                use_llm_naming=use_llm_naming,
            )

    def plan_topic_moves(self, target_dir: str | Path) -> OrganizationPlan:
        with self.index_lock:
            return self.topic_organizer.plan_physical_organization(target_dir)

    def execute_topic_moves_with_confirmation(
        self, plan: OrganizationPlan
    ) -> OrganizationExecutionResult:
        import asyncio

        prev = self.approval_gate._approver
        self.approval_gate.set_approver(
            lambda _act: ApprovalDecision(approved=True, actor="user", note="Confirmed topic plan in UI")
        )
        try:
            with self.index_lock:
                return asyncio.run(
                    self.topic_organizer.execute_organization_plan(plan, self.mcp_client)
                )
        finally:
            self.approval_gate.set_approver(prev)

    def get_stats(self) -> IndexStats:
        return self.store.get_stats()

    def profile_workspace(self) -> FolderProfileReport:
        """Run a read-only stat inventory across approved roots before indexing."""
        return FolderProfiler(self.path_guard, config=self.cfg.indexing).profile(
            embedding_dim=self.cfg.retrieval.embedding_dim
        )

    def get_failed_files(self) -> list[FileRecord]:
        return self.store.get_failed_files()

    def get_audit_entries(self, limit: int = 50) -> list[AuditEntry]:
        return self.audit_logger.list_recent(limit=limit)

    def shutdown(self) -> None:
        self._pause_event.set()
        if self.watcher is not None:
            self.watcher.stop()
