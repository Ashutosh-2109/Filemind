"""Main PySide6 window uniting Filemind sidebar, 5 workspace tabs, polling, and tray."""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from app.ui.desktop.sidebar import SidebarPanel
from app.ui.desktop.tabs_discovery import ChatTab, SearchPreviewTab
from app.ui.desktop.tabs_maintenance import DuplicatesTab, HealthAuditTab, TopicsTab
from app.ui.desktop.theme import build_app_icon
from app.ui.desktop.workers import BackgroundTaskRunner
from app.ui.service import WorkspaceService


class FilemindMainWindow(QtWidgets.QMainWindow):
    """Native Windows desktop interface backed cleanly by WorkspaceService."""

    def __init__(
        self,
        service: WorkspaceService,
        *,
        enable_tray: bool = True,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.service = service
        self.runner = BackgroundTaskRunner(parent=self)
        self._last_was_running = False
        self._last_indexed_count = -1

        self.setWindowTitle("Filemind — Local-First AI File Agent")
        self.resize(1280, 800)
        self.setWindowIcon(build_app_icon())

        central = QtWidgets.QWidget()
        root_layout = QtWidgets.QHBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.sidebar = SidebarPanel(self.service, self.runner)
        splitter.addWidget(self.sidebar)

        self.tabs = QtWidgets.QTabWidget()
        self.chat_tab = ChatTab(self.service, self.runner)
        self.search_tab = SearchPreviewTab(self.service, self.runner)
        self.duplicates_tab = DuplicatesTab(self.service, self.runner)
        self.topics_tab = TopicsTab(self.service, self.runner)
        self.health_tab = HealthAuditTab(self.service, self.runner)

        self.tabs.addTab(self.chat_tab, "Chat")
        self.tabs.addTab(self.search_tab, "Search & Previews")
        self.tabs.addTab(self.duplicates_tab, "Duplicates & Similar")
        self.tabs.addTab(self.topics_tab, "Topics & Organize")
        self.tabs.addTab(self.health_tab, "Health & Audit")
        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([315, 965])

        root_layout.addWidget(splitter)
        self.setCentralWidget(central)

        # Wire state synchronization signals across sidebar & tabs
        self.sidebar.workspace_changed.connect(self._on_workspace_changed)
        self.chat_tab.workspace_dirty.connect(self._on_workspace_changed)
        self.search_tab.workspace_dirty.connect(self._on_workspace_changed)
        self.duplicates_tab.workspace_dirty.connect(self._on_workspace_changed)
        self.topics_tab.workspace_dirty.connect(self._on_workspace_changed)
        self.tabs.currentChanged.connect(self._on_tab_changed)

        # Lightweight UI poll timer for background indexer & watchdog metrics
        self._poll_timer = QtCore.QTimer(self)
        self._poll_timer.setInterval(450)
        self._poll_timer.timeout.connect(self._poll_background_state)
        self._poll_timer.start()

        self.tray_icon: QtWidgets.QSystemTrayIcon | None = None
        if enable_tray and QtWidgets.QSystemTrayIcon.isSystemTrayAvailable():
            self._init_tray()

        # Defer Ollama check off the main thread so startup stays instantaneous
        QtCore.QTimer.singleShot(50, self.sidebar.refresh_ollama_async)

    def _init_tray(self) -> None:
        tray = QtWidgets.QSystemTrayIcon(build_app_icon(), self)
        tray.setToolTip("Filemind — Local AI File Agent")
        menu = QtWidgets.QMenu(self)
        show_act = menu.addAction("Show Filemind")
        show_act.triggered.connect(self._restore_from_tray)
        quit_act = menu.addAction("Exit")
        quit_act.triggered.connect(self.close)
        tray.setContextMenu(menu)
        tray.show()
        self.tray_icon = tray

    @QtCore.Slot()
    def _restore_from_tray(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    @QtCore.Slot()
    def _on_workspace_changed(self) -> None:
        self.sidebar.refresh_status()
        self.chat_tab.refresh_view()
        self.duplicates_tab.refresh_policy_state()
        self.topics_tab.refresh_view()
        self.health_tab.refresh_view()

    @QtCore.Slot(int)
    def _on_tab_changed(self, idx: int) -> None:
        widget = self.tabs.widget(idx)
        if widget is self.health_tab:
            self.health_tab.refresh_view()
        elif widget is self.topics_tab:
            self.topics_tab.refresh_view()
        elif widget is self.duplicates_tab:
            self.duplicates_tab.refresh_policy_state()

    @QtCore.Slot()
    def _poll_background_state(self) -> None:
        snap = self.service.get_index_snapshot()
        stats = self.service.get_stats()
        should_refresh = (
            snap.running
            or self._last_was_running != snap.running
            or self._last_indexed_count != stats.indexed_files
        )
        if should_refresh:
            self.sidebar.refresh_status()
            if self._last_was_running and not snap.running:
                self.health_tab.refresh_view()
                self.topics_tab.refresh_view()
        self._last_was_running = snap.running
        self._last_indexed_count = stats.indexed_files

    def shutdown(self) -> None:
        """Deterministically stop timers, tray icon, workers, and WorkspaceService."""
        if getattr(self, "_did_shutdown", False):
            return
        self._did_shutdown = True
        self._poll_timer.stop()
        if self.tray_icon is not None:
            self.tray_icon.hide()
        self.runner.shutdown(wait_ms=2000)
        self.service.shutdown()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self.shutdown()
        super().closeEvent(event)
