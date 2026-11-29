"""Debounced Watchdog filesystem watcher for live incremental index updates."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from app.core.path_guard import PathGuard, PathSecurityError
from app.indexing.scanner import IncrementalIndexer, IndexingProgress
from app.indexing.vector_sync import VectorIndexSynchronizer, VectorSyncReport


@dataclass(frozen=True)
class WatcherSyncEvent:
    """Summary emitted after flushing a debounced batch of filesystem events."""

    paths_count: int
    index_progress: IndexingProgress
    vector_report: VectorSyncReport


def _should_ignore_filename(path: Path) -> bool:
    name = path.name
    if not name:
        return True
    # Ignore Office temporary lockfiles (~$doc.docx) and transient temp files.
    if name.startswith("~$") or name.casefold().endswith((".tmp", ".crdownload", ".part")):
        return True
    return False


class _DebouncedEventHandler(FileSystemEventHandler):
    """Queues relevant paths inside approved roots without blocking OS observer callbacks."""

    def __init__(self, watcher: "LiveIndexWatcher") -> None:
        super().__init__()
        self._watcher = watcher

    def on_any_event(self, event: FileSystemEvent) -> None:
        if event.is_directory and event.event_type not in {"deleted", "moved"}:
            return
        self._watcher.enqueue_path(event.src_path)
        dest_path = getattr(event, "dest_path", None)
        if dest_path:
            self._watcher.enqueue_path(dest_path)


class LiveIndexWatcher:
    """Monitors approved roots via Watchdog and syncs SQLite + vectors after a debounce delay."""

    def __init__(
        self,
        path_guard: PathGuard,
        indexer: IncrementalIndexer,
        vector_syncer: VectorIndexSynchronizer,
        *,
        index_lock: threading.RLock | None = None,
        debounce_seconds: float = 0.8,
        poll_interval: float = 0.2,
        on_sync: Callable[[WatcherSyncEvent], None] | None = None,
    ) -> None:
        self.path_guard = path_guard
        self.indexer = indexer
        self.vector_syncer = vector_syncer
        self.index_lock = index_lock or threading.RLock()
        self.debounce_seconds = max(0.05, debounce_seconds)
        self.poll_interval = max(0.05, poll_interval)
        self.on_sync = on_sync

        self._queue_lock = threading.Lock()
        self._pending: dict[Path, float] = {}
        self._stop_event = threading.Event()
        self._observer: Observer | None = None
        self._worker: threading.Thread | None = None
        self.batches_processed: int = 0
        self.last_error: str | None = None

    @property
    def is_running(self) -> bool:
        return self._observer is not None and self._observer.is_alive()

    def enqueue_path(self, raw_path: str | Path) -> None:
        """Record a path event timestamp if it passes PathGuard and filename filtering."""
        candidate = Path(raw_path)
        if _should_ignore_filename(candidate):
            return
        try:
            validated = self.path_guard.validate_path(candidate, must_exist=False)
        except PathSecurityError:
            return

        now = time.monotonic()
        with self._queue_lock:
            self._pending[validated] = now

    def start(self) -> None:
        """Start Watchdog observer threads across all approved roots."""
        if self.is_running or not self.path_guard.approved_roots:
            return

        self._stop_event.clear()
        observer = Observer()
        handler = _DebouncedEventHandler(self)
        for root in self.path_guard.approved_roots:
            observer.schedule(handler, str(root), recursive=True)
        observer.start()
        self._observer = observer

        worker = threading.Thread(
            target=self._run_worker, name="FilemindWatchdogWorker", daemon=True
        )
        worker.start()
        self._worker = worker

    def stop(self, timeout: float = 3.0) -> None:
        """Stop Watchdog observer and debounce worker cleanly."""
        self._stop_event.set()
        if self._observer is not None:
            self._observer.stop()
            self._observer.join(timeout=timeout)
            self._observer = None
        if self._worker is not None:
            self._worker.join(timeout=timeout)
            self._worker = None

    def flush_now(self, *, ignore_debounce: bool = True) -> WatcherSyncEvent | None:
        """Synchronize ready queued paths immediately (also used deterministically in tests)."""
        now = time.monotonic()
        with self._queue_lock:
            if not self._pending:
                return None
            if ignore_debounce:
                ready = list(self._pending.keys())
                self._pending.clear()
            else:
                ready = [
                    p
                    for p, ts in self._pending.items()
                    if (now - ts) >= self.debounce_seconds
                ]
                for p in ready:
                    del self._pending[p]

        if not ready:
            return None

        try:
            with self.index_lock:
                prog = self.indexer.sync_paths(ready, notes="watchdog_live_sync")
                rep = self.vector_syncer.sync()
            event = WatcherSyncEvent(
                paths_count=len(ready),
                index_progress=prog,
                vector_report=rep,
            )
            self.batches_processed += 1
            self.last_error = None
            if self.on_sync is not None:
                self.on_sync(event)
            return event
        except Exception as exc:
            self.last_error = str(exc)
            return None

    def _run_worker(self) -> None:
        while not self._stop_event.wait(self.poll_interval):
            self.flush_now(ignore_debounce=False)
