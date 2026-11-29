"""Qt thread-pool worker primitives keeping GUI operations responsive."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6 import QtCore


class TaskSignals(QtCore.QObject):
    """Signals emitted from a background QRunnable back onto the Qt GUI thread."""

    finished = QtCore.Signal(object)
    failed = QtCore.Signal(str)


class FunctionWorker(QtCore.QRunnable):
    """Generic QThreadPool task wrapper for running blocking WorkspaceService calls."""

    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        super().__init__()
        # Python's BackgroundTaskRunner manages lifetime cleanly until signal delivery.
        self.setAutoDelete(False)
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        self.signals = TaskSignals()

    @QtCore.Slot()
    def run(self) -> None:
        try:
            result = self.fn(*self.args, **self.kwargs)
        except Exception as exc:  # pragma: no cover - defensive runtime bridge
            try:
                self.signals.failed.emit(f"{type(exc).__name__}: {exc}")
            except RuntimeError:
                pass
        else:
            try:
                self.signals.finished.emit(result)
            except RuntimeError:
                pass


class _CallbackBridge(QtCore.QObject):
    """QObject living on the GUI thread so queued signals run UI callbacks safely."""

    def __init__(
        self,
        parent: QtCore.QObject,
        on_done: Callable[[bool, Any], None],
    ) -> None:
        super().__init__(parent)
        self._on_done = on_done

    @QtCore.Slot(object)
    def handle_ok(self, payload: Any) -> None:
        self._on_done(True, payload)
        self.deleteLater()

    @QtCore.Slot(str)
    def handle_err(self, message: str) -> None:
        self._on_done(False, message)
        self.deleteLater()


class BackgroundTaskRunner(QtCore.QObject):
    """Tracks active workers and safely marshals results back onto the Qt main thread."""

    def __init__(
        self,
        parent: QtCore.QObject | None = None,
        pool: QtCore.QThreadPool | None = None,
    ) -> None:
        super().__init__(parent)
        self._pool = pool or QtCore.QThreadPool(self)
        self._active: set[FunctionWorker] = set()
        self._closing = False

    def submit(
        self,
        fn: Callable[..., Any],
        *args: Any,
        on_success: Callable[[Any], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        **kwargs: Any,
    ) -> FunctionWorker:
        worker = FunctionWorker(fn, *args, **kwargs)
        self._active.add(worker)

        def _done(ok: bool, payload: Any) -> None:
            self._active.discard(worker)
            if self._closing:
                return
            if ok:
                if on_success is not None:
                    on_success(payload)
            elif on_error is not None:
                on_error(str(payload))

        bridge = _CallbackBridge(self, _done)
        worker.signals.finished.connect(
            bridge.handle_ok, QtCore.Qt.ConnectionType.QueuedConnection
        )
        worker.signals.failed.connect(
            bridge.handle_err, QtCore.Qt.ConnectionType.QueuedConnection
        )
        self._pool.start(worker)
        return worker

    def shutdown(self, wait_ms: int = 3000) -> None:
        self._closing = True
        self._pool.waitForDone(wait_ms)
        self._active.clear()
