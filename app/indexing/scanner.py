"""Incremental filesystem scanner with SHA-256 move detection, checkpoints, and pause/resume."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from app.core.config import IndexingConfig
from app.core.exclusions import check_size_exclusion, is_transient_temp_file
from app.core.path_guard import PathGuard, PathSecurityError
from app.document_processing.chunker import SectionAwareChunker
from app.document_processing.extractors import ExtractedDocument, ExtractionError, ExtractorRegistry
from app.document_processing.timeout_extractor import (
    ExtractionTimeoutError,
    IsolatedExtractorSession,
)
from app.indexing.hashing import compute_sha256
from app.indexing.store import IndexStore, normalize_win_path
from app.indexing.win_attributes import is_cloud_placeholder


@dataclass
class IndexingProgress:
    """Live progress and summary counters for an indexing run."""

    run_id: int
    status: str = "running"
    stage: str = "discovering"
    files_total: int = 0
    files_scanned: int = 0
    files_indexed: int = 0
    files_skipped_unchanged: int = 0
    files_moved: int = 0
    files_deleted: int = 0
    files_failed: int = 0
    files_timed_out: int = 0
    files_needs_ocr: int = 0
    files_skipped_limit_or_cloud: int = 0
    current_path: str | None = None
    last_event_message: str | None = None
    indexed_files_list: list[str] = field(default_factory=list)
    unchanged_files_list: list[str] = field(default_factory=list)
    skipped_files_list: list[str] = field(default_factory=list)
    failed_files_list: list[str] = field(default_factory=list)
    timed_out_files_list: list[str] = field(default_factory=list)
    remaining_files_list: list[str] = field(default_factory=list)


_MAX_PROGRESS_LIST_ITEMS = 500


def _append_bounded(items: list[str], value: str, cap: int = _MAX_PROGRESS_LIST_ITEMS) -> None:
    if len(items) < cap:
        items.append(value)


ProgressCallback = Callable[[IndexingProgress], None]


class IncrementalIndexer:
    """Scans approved roots directly via Python I/O, indexing only changed content."""

    def __init__(
        self,
        store: IndexStore,
        path_guard: PathGuard,
        *,
        extractors: ExtractorRegistry | None = None,
        chunker: SectionAwareChunker | None = None,
        config: IndexingConfig | None = None,
        checkpoint_batch_size: int = 20,
        max_retries: int = 2,
        worker_fn: Callable[[Path], ExtractedDocument] | None = None,
    ) -> None:
        self.store = store
        self.path_guard = path_guard
        self.config = config or IndexingConfig()
        self.extractors = extractors or ExtractorRegistry(
            enable_ocr=self.config.enable_ocr_fallback,
            ocr_dpi=self.config.ocr_dpi,
            ocr_max_pages=self.config.ocr_max_pages,
        )
        self.chunker = chunker or SectionAwareChunker(
            chunk_size_chars=self.config.chunk_size_chars,
            chunk_overlap_chars=self.config.chunk_overlap_chars,
        )
        self.checkpoint_batch_size = max(1, checkpoint_batch_size)
        self.max_retries = max(0, max_retries)
        self.worker_fn = worker_fn

    def _discover_root_files(self, root: Path) -> list[Path]:
        """Walk one approved root iteratively using os.scandir and PathGuard filters."""
        discovered: list[Path] = []
        stack: list[Path] = [root]

        while stack:
            current_dir = stack.pop()
            try:
                with os.scandir(current_dir) as it:
                    entries = sorted(it, key=lambda e: e.name.casefold())
            except OSError:
                continue

            subdirs: list[Path] = []
            for entry in entries:
                entry_path = Path(entry.path)
                try:
                    is_dir = entry.is_dir(follow_symlinks=False)
                    is_file = entry.is_file(follow_symlinks=False)
                except OSError:
                    continue

                if is_dir:
                    try:
                        validated_dir = self.path_guard.validate_path(
                            entry_path, must_exist=True, allow_dir=True, allow_file=False
                        )
                        subdirs.append(validated_dir)
                    except PathSecurityError:
                        continue
                elif is_file:
                    if is_transient_temp_file(entry_path) or not self.extractors.supports(entry_path):
                        continue
                    try:
                        validated_file = self.path_guard.validate_path(
                            entry_path, must_exist=True, allow_dir=False, allow_file=True
                        )
                        discovered.append(validated_file)
                    except PathSecurityError:
                        continue

            # Push in reverse sorted order so stack pop visits lexicographically.
            stack.extend(reversed(subdirs))

        return discovered

    def _flush_checkpoint(self, progress: IndexingProgress) -> None:
        self.store.update_run_checkpoint(
            progress.run_id,
            files_scanned=progress.files_scanned,
            files_indexed=progress.files_indexed,
            files_skipped_unchanged=progress.files_skipped_unchanged,
            files_moved=progress.files_moved,
            files_deleted=progress.files_deleted,
            files_failed=progress.files_failed,
            last_checkpoint_path=progress.current_path,
        )

    def index_all(
        self,
        *,
        pause_event: threading.Event | None = None,
        progress_callback: ProgressCallback | None = None,
        force_retry_failed: bool = False,
        notes: str | None = None,
    ) -> IndexingProgress:
        """Run an incremental, checkpointed index pass across all approved roots."""
        if not self.path_guard.approved_roots:
            raise ValueError("Cannot index without at least one approved root directory.")

        run_id = self.store.start_run(notes=notes)
        progress = IndexingProgress(
            run_id=run_id,
            stage="discovering",
            last_event_message="Discovering files under approved roots...",
        )
        if progress_callback is not None:
            progress_callback(progress)

        max_bytes = self.config.max_file_size_mb * 1024 * 1024
        seen_by_root: dict[int, set[str]] = {}
        discovered_batches: list[tuple[int, set[str], list[Path]]] = []

        try:
            for root in self.path_guard.approved_roots:
                if pause_event is not None and pause_event.is_set():
                    progress.status = "paused"
                    progress.stage = "paused"
                    progress.last_event_message = "Indexing paused during folder discovery."
                    self._flush_checkpoint(progress)
                    self.store.finish_run(run_id, status="paused")
                    if progress_callback is not None:
                        progress_callback(progress)
                    return progress

                root_id = self.store.ensure_root(root)
                seen_norm_paths: set[str] = set()
                seen_by_root[root_id] = seen_norm_paths
                files = self._discover_root_files(root)
                discovered_batches.append((root_id, seen_norm_paths, files))
                progress.files_total += len(files)

            progress.last_event_message = (
                f"Discovered {progress.files_total} supported file(s) across "
                f"{len(self.path_guard.approved_roots)} root(s)."
            )
            discovered_queue = [
                str(file_path) for _, _, files in discovered_batches for file_path in files
            ]
            progress.remaining_files_list = discovered_queue[:_MAX_PROGRESS_LIST_ITEMS]
            if progress_callback is not None:
                progress_callback(progress)

            cursor_idx = 0
            with IsolatedExtractorSession(
                self.extractors,
                timeout_seconds=self.config.per_file_timeout_seconds,
                worker_fn=self.worker_fn,
            ) as ext_session:
                for root_id, seen_norm_paths, files in discovered_batches:
                    for file_path in files:
                        if pause_event is not None and pause_event.is_set():
                            progress.status = "paused"
                            progress.stage = "paused"
                            progress.remaining_files_list = discovered_queue[
                                cursor_idx : cursor_idx + _MAX_PROGRESS_LIST_ITEMS
                            ]
                            progress.last_event_message = "Indexing paused cleanly."
                            self._flush_checkpoint(progress)
                            self.store.finish_run(run_id, status="paused")
                            if progress_callback is not None:
                                progress_callback(progress)
                            return progress

                        progress.current_path = str(file_path)
                        progress.files_scanned += 1
                        norm_path = normalize_win_path(file_path)
                        seen_norm_paths.add(norm_path)

                        self._process_single_file(
                            root_id=root_id,
                            file_path=file_path,
                            norm_path=norm_path,
                            max_bytes=max_bytes,
                            force_retry_failed=force_retry_failed,
                            progress=progress,
                            ext_session=ext_session,
                            progress_callback=progress_callback,
                        )
                        cursor_idx += 1
                        progress.remaining_files_list = discovered_queue[
                            cursor_idx : cursor_idx + _MAX_PROGRESS_LIST_ITEMS
                        ]

                        if progress.files_scanned % self.checkpoint_batch_size == 0:
                            self._flush_checkpoint(progress)
                        if progress_callback is not None:
                            progress_callback(progress)

            # Reconcile deleted or newly-excluded files & removed roots only after an unpaused pass.
            progress.stage = "reconciling"
            progress.last_event_message = "Reconciling deleted or excluded files..."
            if progress_callback is not None:
                progress_callback(progress)

            for root_id, seen_norm_paths in seen_by_root.items():
                active = self.store.list_active_files_under_root(root_id)
                stale_ids = [
                    rec.id
                    for rec in active
                    if rec.norm_path not in seen_norm_paths
                ]
                if stale_ids:
                    progress.files_deleted += self.store.mark_files_deleted(stale_ids)
            progress.files_deleted += self.store.purge_inactive_root_files(list(seen_by_root.keys()))

            progress.status = "completed"
            progress.stage = "completed"
            progress.last_event_message = (
                f"Scan completed: {progress.files_indexed} indexed, "
                f"{progress.files_timed_out} timed out, {progress.files_failed} failed."
            )
            self._flush_checkpoint(progress)
            self.store.finish_run(run_id, status="completed")
            if progress_callback is not None:
                progress_callback(progress)
            return progress
        except Exception as exc:
            progress.status = "failed"
            progress.stage = "failed"
            progress.last_event_message = f"Indexing aborted: {exc}"
            self._flush_checkpoint(progress)
            self.store.finish_run(run_id, status="failed")
            if progress_callback is not None:
                progress_callback(progress)
            raise

    def sync_paths(
        self,
        paths: Sequence[str | Path],
        *,
        notes: str = "watchdog_sync",
    ) -> IndexingProgress:
        """Incrementally index, re-attach moved, or delete a batch of changed paths."""
        if not paths:
            return IndexingProgress(run_id=0, status="completed", stage="completed")

        run_id = self.store.start_run(notes=notes)
        progress = IndexingProgress(run_id=run_id, stage="scanning", files_total=len(paths))
        max_bytes = self.config.max_file_size_mb * 1024 * 1024
        seen_norm: set[str] = set()

        try:
            with IsolatedExtractorSession(
                self.extractors,
                timeout_seconds=self.config.per_file_timeout_seconds,
                worker_fn=self.worker_fn,
            ) as ext_session:
                for raw in paths:
                    candidate = Path(raw)
                    try:
                        validated = self.path_guard.validate_path(candidate, must_exist=False)
                    except PathSecurityError:
                        continue

                    norm = normalize_win_path(validated)
                    if norm in seen_norm:
                        continue
                    seen_norm.add(norm)

                    if not os.path.lexists(validated):
                        progress.current_path = str(validated)
                        progress.files_scanned += 1
                        existing = self.store.get_file_by_norm_path(norm)
                        if existing is not None and existing.status != "deleted":
                            progress.files_deleted += self.store.mark_files_deleted([existing.id])
                            continue
                        # Handle deleted or moved folders containing indexed files.
                        dir_prefix = norm + os.sep
                        for root in self.path_guard.approved_roots:
                            if validated.is_relative_to(root):
                                root_id = self.store.ensure_root(root)
                                missing_ids = [
                                    rec.id
                                    for rec in self.store.list_active_files_under_root(root_id)
                                    if rec.norm_path.startswith(dir_prefix) and not Path(rec.path).exists()
                                ]
                                if missing_ids:
                                    progress.files_deleted += self.store.mark_files_deleted(missing_ids)
                        continue

                    if (
                        validated.is_dir()
                        or is_transient_temp_file(validated)
                        or not self.extractors.supports(validated)
                    ):
                        continue

                    matched_root: Path | None = None
                    for root in self.path_guard.approved_roots:
                        if validated.is_relative_to(root):
                            matched_root = root
                            break
                    if matched_root is None:
                        continue

                    root_id = self.store.ensure_root(matched_root)
                    progress.current_path = str(validated)
                    progress.files_scanned += 1
                    self._process_single_file(
                        root_id=root_id,
                        file_path=validated,
                        norm_path=norm,
                        max_bytes=max_bytes,
                        force_retry_failed=False,
                        progress=progress,
                        ext_session=ext_session,
                    )

            progress.status = "completed"
            progress.stage = "completed"
            self._flush_checkpoint(progress)
            self.store.finish_run(run_id, status="completed")
            return progress
        except Exception as exc:
            progress.status = "failed"
            progress.stage = "failed"
            progress.last_event_message = f"Live sync aborted: {exc}"
            self._flush_checkpoint(progress)
            self.store.finish_run(run_id, status="failed")
            raise

    def _process_single_file(
        self,
        *,
        root_id: int,
        file_path: Path,
        norm_path: str,
        max_bytes: int,
        force_retry_failed: bool,
        progress: IndexingProgress,
        ext_session: IsolatedExtractorSession | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        del max_bytes  # Superseded by config passed into check_size_exclusion.
        progress.stage = "scanning"
        try:
            st = file_path.stat()
        except OSError as exc:
            self.store.mark_file_status(
                root_id=root_id,
                path=file_path,
                size_bytes=0,
                mtime_ns=0,
                status="failed",
                run_id=progress.run_id,
                error_message=str(exc),
                increment_retry=True,
            )
            progress.files_failed += 1
            _append_bounded(progress.failed_files_list, f"{file_path} ({exc})")
            progress.last_event_message = f"Failed reading {file_path.name}: {exc}"
            return

        size_bytes = int(st.st_size)
        mtime_ns = int(st.st_mtime_ns)

        if self.config.skip_cloud_placeholders and is_cloud_placeholder(file_path):
            self.store.mark_file_status(
                root_id=root_id,
                path=file_path,
                size_bytes=size_bytes,
                mtime_ns=mtime_ns,
                status="skipped_cloud",
                run_id=progress.run_id,
                error_message="Skipped OneDrive/cloud-only placeholder file.",
            )
            progress.files_skipped_limit_or_cloud += 1
            _append_bounded(progress.skipped_files_list, f"{file_path} (OneDrive/cloud placeholder)")
            progress.last_event_message = f"Skipped cloud placeholder: {file_path.name}"
            return

        size_reason = check_size_exclusion(
            file_path,
            size_bytes,
            max_file_size_mb=self.config.max_file_size_mb,
            max_data_blob_mb=self.config.max_data_blob_mb,
            data_blob_extensions=self.config.data_blob_extensions,
        )
        if size_reason is not None:
            self.store.mark_file_status(
                root_id=root_id,
                path=file_path,
                size_bytes=size_bytes,
                mtime_ns=mtime_ns,
                status="skipped_size",
                run_id=progress.run_id,
                error_message=size_reason,
            )
            progress.files_skipped_limit_or_cloud += 1
            _append_bounded(progress.skipped_files_list, f"{file_path} ({size_reason})")
            progress.last_event_message = f"Skipped {file_path.name}: {size_reason}"
            return

        existing = self.store.get_file_by_norm_path(norm_path)
        if existing is not None and existing.size_bytes == size_bytes and existing.mtime_ns == mtime_ns:
            if existing.status == "indexed":
                progress.files_skipped_unchanged += 1
                _append_bounded(progress.unchanged_files_list, str(file_path))
                return
            if existing.status == "needs_ocr" and not force_retry_failed:
                progress.files_needs_ocr += 1
                progress.files_skipped_unchanged += 1
                _append_bounded(progress.unchanged_files_list, f"{file_path} (needs OCR)")
                return
            if existing.status == "timeout" and not force_retry_failed:
                progress.files_timed_out += 1
                _append_bounded(
                    progress.timed_out_files_list,
                    f"{file_path} ({existing.error_message or 'cached timeout'})",
                )
                return
            if (
                existing.status == "failed"
                and not force_retry_failed
                and existing.retry_count >= self.max_retries
            ):
                progress.files_failed += 1
                _append_bounded(
                    progress.failed_files_list,
                    f"{file_path} ({existing.error_message or 'max retries reached'})",
                )
                return

        progress.stage = "hashing"
        progress.last_event_message = f"Hashing {file_path.name}"
        try:
            sha256 = compute_sha256(file_path)
        except OSError as exc:
            self.store.mark_file_status(
                root_id=root_id,
                path=file_path,
                size_bytes=size_bytes,
                mtime_ns=mtime_ns,
                status="failed",
                run_id=progress.run_id,
                error_message=f"Failed reading file for SHA-256: {exc}",
                increment_retry=True,
            )
            progress.files_failed += 1
            _append_bounded(progress.failed_files_list, f"{file_path} ({exc})")
            progress.last_event_message = f"Hash failed for {file_path.name}: {exc}"
            return

        # Fast path 1: same path had only mtime touched without content change.
        if (
            existing is not None
            and existing.status == "indexed"
            and existing.sha256 == sha256
        ):
            self.store.touch_file_mtime(existing.id, mtime_ns, progress.run_id)
            progress.files_skipped_unchanged += 1
            _append_bounded(progress.unchanged_files_list, str(file_path))
            return

        # Fast path 2: file was moved/renamed from a previous path that no longer exists.
        for candidate in self.store.find_files_by_sha256(sha256, exclude_norm_path=norm_path):
            if not Path(candidate.path).exists():
                self.store.reattach_moved_file(
                    file_id=candidate.id,
                    root_id=root_id,
                    new_path=file_path,
                    mtime_ns=mtime_ns,
                    run_id=progress.run_id,
                )
                progress.files_moved += 1
                _append_bounded(progress.indexed_files_list, f"{file_path} (moved/reattached)")
                progress.last_event_message = f"Reattached moved file: {file_path.name}"
                return

        # Extract, chunk, and persist newly added or modified content.
        progress.stage = "extracting"
        progress.last_event_message = f"Extracting text from {file_path.name}"
        if progress_callback is not None:
            progress_callback(progress)
        try:
            extracted = (
                ext_session.extract(file_path)
                if ext_session is not None
                else self.extractors.extract(file_path)
            )
            if extracted.status == "needs_ocr":
                self.store.mark_file_status(
                    root_id=root_id,
                    path=file_path,
                    size_bytes=size_bytes,
                    mtime_ns=mtime_ns,
                    status="needs_ocr",
                    run_id=progress.run_id,
                    sha256=sha256,
                    error_message=extracted.warning,
                )
                progress.files_needs_ocr += 1
                _append_bounded(progress.skipped_files_list, f"{file_path} (needs OCR / blank)")
                progress.last_event_message = f"Needs OCR: {file_path.name}"
                return

            progress.stage = "chunking"
            progress.last_event_message = f"Chunking {file_path.name}"
            chunks = self.chunker.chunk_document(extracted)
            self.store.upsert_indexed_file(
                root_id=root_id,
                path=file_path,
                size_bytes=size_bytes,
                mtime_ns=mtime_ns,
                sha256=sha256,
                chunks=chunks,
                run_id=progress.run_id,
            )
            progress.files_indexed += 1
            _append_bounded(progress.indexed_files_list, str(file_path))
            progress.last_event_message = f"Indexed {file_path.name} ({len(chunks)} chunks)"
        except ExtractionTimeoutError as exc:
            self.store.mark_file_status(
                root_id=root_id,
                path=file_path,
                size_bytes=size_bytes,
                mtime_ns=mtime_ns,
                status="timeout",
                run_id=progress.run_id,
                sha256=sha256,
                error_message=str(exc),
                increment_retry=True,
            )
            progress.files_timed_out += 1
            _append_bounded(progress.timed_out_files_list, f"{file_path} ({exc})")
            progress.last_event_message = f"Timed out: {file_path.name} ({exc})"
        except (ExtractionError, OSError) as exc:
            self.store.mark_file_status(
                root_id=root_id,
                path=file_path,
                size_bytes=size_bytes,
                mtime_ns=mtime_ns,
                status="failed",
                run_id=progress.run_id,
                sha256=sha256,
                error_message=str(exc),
                increment_retry=True,
            )
            progress.files_failed += 1
            _append_bounded(progress.failed_files_list, f"{file_path} ({exc})")
            progress.last_event_message = f"Failed: {file_path.name} ({exc})"
