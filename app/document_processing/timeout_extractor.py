"""Process-isolated document extraction with hard per-file timeout cancellation."""

from __future__ import annotations

import multiprocessing
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Callable

from app.document_processing.extractors import ExtractionError, ExtractorRegistry
from app.document_processing.models import ExtractedDocument


class ExtractionTimeoutError(TimeoutError):
    """Raised when extracting a single document exceeds the configured time budget."""


def _extraction_worker_main(
    conn: Connection,
    handler_override: Callable[[Path], ExtractedDocument] | None = None,
    enable_ocr: bool = True,
    ocr_dpi: int = 150,
    ocr_max_pages: int = 40,
) -> None:
    """Long-lived spawned worker loop extracting one file per IPC message."""
    registry = (
        ExtractorRegistry(
            enable_ocr=enable_ocr,
            ocr_dpi=ocr_dpi,
            ocr_max_pages=ocr_max_pages,
        )
        if handler_override is None
        else None
    )
    try:
        conn.send(("ready", None))
    except (EOFError, OSError):
        return
    try:
        while True:
            try:
                raw_path = conn.recv()
            except (EOFError, OSError):
                break
            if raw_path is None:
                break
            try:
                target = Path(str(raw_path))
                if handler_override is not None:
                    result = handler_override(target)
                else:
                    assert registry is not None
                    result = registry.extract(target)
                conn.send(("ok", result))
            except ExtractionError as exc:
                conn.send(("extraction_error", str(exc)))
            except Exception as exc:  # pragma: no cover - defensive worker guard
                conn.send(("extraction_error", f"{type(exc).__name__}: {exc}"))
    finally:
        try:
            conn.close()
        except OSError:
            pass


class IsolatedExtractorSession:
    """Runs extraction in a killable worker process so hung files cannot block indexing."""

    def __init__(
        self,
        extractors: ExtractorRegistry | None = None,
        *,
        timeout_seconds: float = 30.0,
        worker_fn: Callable[[Path], ExtractedDocument] | None = None,
    ) -> None:
        self.extractors = extractors or ExtractorRegistry()
        self.timeout_seconds = max(0.0, float(timeout_seconds))
        self._worker_fn = worker_fn
        self._ctx = multiprocessing.get_context("spawn")
        self._proc: multiprocessing.Process | None = None
        self._conn: Connection | None = None

    def __enter__(self) -> "IsolatedExtractorSession":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def _ensure_worker(self) -> None:
        if self._proc is not None and self._proc.is_alive() and self._conn is not None:
            return
        self._kill_worker()
        parent_conn, child_conn = self._ctx.Pipe(duplex=True)
        proc = self._ctx.Process(
            target=_extraction_worker_main,
            args=(
                child_conn,
                self._worker_fn,
                self.extractors.enable_ocr,
                self.extractors.ocr_dpi,
                self.extractors.ocr_max_pages,
            ),
            daemon=True,
        )
        proc.start()
        child_conn.close()
        startup_budget = max(15.0, self.timeout_seconds)
        if not parent_conn.poll(startup_budget):
            parent_conn.close()
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=2.0)
            raise ExtractionError("Extraction worker failed to initialize within startup budget.")
        ready_tag, _ = parent_conn.recv()
        if ready_tag != "ready":
            parent_conn.close()
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=2.0)
            raise ExtractionError("Extraction worker returned unexpected startup handshake.")
        self._conn = parent_conn
        self._proc = proc

    def _kill_worker(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None
        if self._proc is not None:
            if self._proc.is_alive():
                try:
                    self._proc.kill()
                except OSError:
                    pass
                self._proc.join(timeout=2.0)
            self._proc = None

    def extract(self, path: Path) -> ExtractedDocument:
        """Extract one file cleanly, killing and respawning the worker on hang or crash."""
        if self.timeout_seconds <= 0.0:
            if self._worker_fn is not None:
                return self._worker_fn(path)
            return self.extractors.extract(path)

        self._ensure_worker()
        assert self._conn is not None

        try:
            self._conn.send(str(path))
            if not self._conn.poll(self.timeout_seconds):
                self._kill_worker()
                raise ExtractionTimeoutError(
                    f"Extraction exceeded per-file timeout of {self.timeout_seconds:.1f}s."
                )
            status_tag, payload = self._conn.recv()
        except ExtractionTimeoutError:
            raise
        except (EOFError, OSError, BrokenPipeError) as exc:
            self._kill_worker()
            raise ExtractionError(
                f"Extraction worker exited unexpectedly while reading {path.name}: {exc}"
            ) from exc

        if status_tag == "ok":
            assert isinstance(payload, ExtractedDocument)
            return payload
        raise ExtractionError(str(payload))

    def close(self) -> None:
        """Gracefully stop any active extraction worker process."""
        if self._conn is not None and self._proc is not None and self._proc.is_alive():
            try:
                self._conn.send(None)
                self._proc.join(timeout=1.0)
            except (OSError, ValueError):
                pass
        self._kill_worker()
