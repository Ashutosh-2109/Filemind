"""Left control sidebar for approved roots, safety mode, indexing, and live sync."""

from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore, QtWidgets

from app.core.path_guard import PathSecurityError
from app.ui.desktop.workers import BackgroundTaskRunner
from app.ui.service import WorkspaceService


class SidebarPanel(QtWidgets.QFrame):
    """Workspace control sidebar wired to WorkspaceService."""

    workspace_changed = QtCore.Signal()

    def __init__(
        self,
        service: WorkspaceService,
        runner: BackgroundTaskRunner,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("SidebarFrame")
        self.setMinimumWidth(290)
        self.setMaximumWidth(380)
        self.service = service
        self.runner = runner
        self._syncing_controls = False

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        title = QtWidgets.QLabel("Filemind")
        title.setObjectName("BrandTitle")
        subtitle = QtWidgets.QLabel("Local-first AI file agent (Windows)")
        subtitle.setObjectName("MutedLabel")
        layout.addWidget(title)
        layout.addWidget(subtitle)

        # Policy section
        self.policy_badge = QtWidgets.QLabel("Policy: READ-ONLY")
        self.read_only_checkbox = QtWidgets.QCheckBox("Read-Only Safety Mode (Recommended)")
        self.read_only_checkbox.toggled.connect(self._on_read_only_toggled)
        layout.addWidget(self.policy_badge)
        layout.addWidget(self.read_only_checkbox)

        # Approved folders section
        roots_lbl = QtWidgets.QLabel("Approved Folders")
        roots_lbl.setObjectName("SectionTitle")
        layout.addWidget(roots_lbl)

        self.roots_list = QtWidgets.QListWidget()
        self.roots_list.setMaximumHeight(135)
        layout.addWidget(self.roots_list)

        btn_row1 = QtWidgets.QHBoxLayout()
        self.browse_btn = QtWidgets.QPushButton("Add Folder...")
        self.browse_btn.setObjectName("PrimaryButton")
        self.browse_btn.clicked.connect(self._on_browse_folder)
        self.add_sample_btn = QtWidgets.QPushButton("Use Sample")
        self.add_sample_btn.clicked.connect(self._on_add_sample)
        btn_row1.addWidget(self.browse_btn)
        btn_row1.addWidget(self.add_sample_btn)
        layout.addLayout(btn_row1)

        self.remove_root_btn = QtWidgets.QPushButton("Remove Selected Folder")
        self.remove_root_btn.clicked.connect(self._on_remove_selected_root)
        layout.addWidget(self.remove_root_btn)

        # Indexing & Watchdog section
        idx_lbl = QtWidgets.QLabel("Indexing & Live Sync")
        idx_lbl.setObjectName("SectionTitle")
        layout.addWidget(idx_lbl)

        idx_btns = QtWidgets.QHBoxLayout()
        self.start_index_btn = QtWidgets.QPushButton("Start / Resume")
        self.start_index_btn.setObjectName("PrimaryButton")
        self.start_index_btn.clicked.connect(self._on_start_indexing)
        self.pause_index_btn = QtWidgets.QPushButton("Pause")
        self.pause_index_btn.clicked.connect(self._on_pause_indexing)
        idx_btns.addWidget(self.start_index_btn)
        idx_btns.addWidget(self.pause_index_btn)
        layout.addLayout(idx_btns)

        self.index_progress = QtWidgets.QProgressBar()
        self.index_progress.setRange(0, 100)
        self.index_progress.setValue(0)
        layout.addWidget(self.index_progress)

        self.index_status_label = QtWidgets.QLabel("Job status: idle")
        self.index_status_label.setWordWrap(True)
        self.index_status_label.setObjectName("MutedLabel")
        layout.addWidget(self.index_status_label)

        self.metrics_label = QtWidgets.QLabel("Indexed: 0 | Chunks: 0 | Vectors: 0")
        self.metrics_label.setWordWrap(True)
        layout.addWidget(self.metrics_label)

        self.watch_checkbox = QtWidgets.QCheckBox("Live Watchdog Sync")
        self.watch_checkbox.toggled.connect(self._on_watch_toggled)
        layout.addWidget(self.watch_checkbox)

        layout.addStretch(1)

        self.ollama_label = QtWidgets.QLabel("Ollama: checking...")
        self.ollama_label.setObjectName("BadgeMuted")
        layout.addWidget(self.ollama_label)

        self.refresh_status()

    def _add_root_path(self, candidate: str) -> None:
        current = [str(r) for r in self.service.approved_roots]
        updated = list(dict.fromkeys([*current, candidate]))
        try:
            self.service.configure_workspace(
                updated, read_only=self.service.approval_gate.read_only
            )
        except PathSecurityError as exc:
            QtWidgets.QMessageBox.warning(self, "Folder Blocked by PathGuard", str(exc))
            return
        self.refresh_status()
        self.workspace_changed.emit()

    @QtCore.Slot(bool)
    def _on_read_only_toggled(self, checked: bool) -> None:
        if self._syncing_controls:
            return
        self.service.set_read_only(checked)
        self.refresh_status()
        self.workspace_changed.emit()

    @QtCore.Slot()
    def _on_browse_folder(self) -> None:
        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select Approved Folder for Filemind",
            str(Path.home()),
        )
        if chosen:
            self._add_root_path(chosen)

    @QtCore.Slot()
    def _on_add_sample(self) -> None:
        sample = self.service.cfg.project_root / "tests" / "fixtures" / "sample_corpus"
        self._add_root_path(str(sample.resolve()))

    @QtCore.Slot()
    def _on_remove_selected_root(self) -> None:
        row = self.roots_list.currentRow()
        roots = [str(r) for r in self.service.approved_roots]
        if row < 0 or row >= len(roots):
            return
        updated = [r for idx, r in enumerate(roots) if idx != row]
        self.service.configure_workspace(
            updated, read_only=self.service.approval_gate.read_only
        )
        self.refresh_status()
        self.workspace_changed.emit()

    @QtCore.Slot()
    def _on_start_indexing(self) -> None:
        try:
            self.service.start_indexing(background=True)
        except ValueError as exc:
            QtWidgets.QMessageBox.information(self, "Approve a Folder First", str(exc))
            return
        self.refresh_status()

    @QtCore.Slot()
    def _on_pause_indexing(self) -> None:
        self.service.pause_indexing()
        self.refresh_status()

    @QtCore.Slot(bool)
    def _on_watch_toggled(self, checked: bool) -> None:
        if self._syncing_controls:
            return
        self.service.set_watcher_enabled(checked)
        self.refresh_status()

    def set_ollama_status(self, online: bool) -> None:
        model = self.service.cfg.llm.model
        if online:
            self.ollama_label.setText(f"Ollama ({model}): ONLINE")
            self.ollama_label.setObjectName("BadgeSafe")
        else:
            self.ollama_label.setText(f"Ollama ({model}): OFFLINE (fallback)")
            self.ollama_label.setObjectName("BadgeMuted")
        self.ollama_label.style().unpolish(self.ollama_label)
        self.ollama_label.style().polish(self.ollama_label)

    def refresh_ollama_async(self) -> None:
        self.runner.submit(
            self.service.llm_client.is_available,
            on_success=lambda ok: self.set_ollama_status(bool(ok)),
            on_error=lambda _err: self.set_ollama_status(False),
        )

    def refresh_status(self) -> None:
        """Synchronize sidebar widgets cleanly with current WorkspaceService state."""
        self._syncing_controls = True
        try:
            ro = self.service.approval_gate.read_only
            self.read_only_checkbox.setChecked(ro)
            if ro:
                self.policy_badge.setText("Policy: READ-ONLY")
                self.policy_badge.setObjectName("BadgeSafe")
            else:
                self.policy_badge.setText("Policy: APPROVAL-GATED WRITES")
                self.policy_badge.setObjectName("BadgeWrite")
            self.policy_badge.style().unpolish(self.policy_badge)
            self.policy_badge.style().polish(self.policy_badge)

            roots = [str(r) for r in self.service.approved_roots]
            existing_items = [
                self.roots_list.item(i).text() for i in range(self.roots_list.count())
            ]
            if existing_items != roots:
                self.roots_list.clear()
                self.roots_list.addItems(roots)

            snap = self.service.get_index_snapshot()
            stats = self.service.get_stats()
            has_roots = bool(roots)
            self.remove_root_btn.setEnabled(has_roots)
            self.start_index_btn.setEnabled(has_roots and not snap.running)
            self.pause_index_btn.setEnabled(snap.running)

            watching = self.service.watcher is not None and self.service.watcher.is_running
            self.watch_checkbox.setEnabled(has_roots)
            self.watch_checkbox.setChecked(watching)

            if snap.running:
                self.index_progress.setRange(0, 0)
                cur = Path(snap.current_path).name if snap.current_path else "..."
                self.index_status_label.setText(f"Indexing ({snap.files_scanned} scanned): {cur}")
            else:
                self.index_progress.setRange(0, 100)
                self.index_progress.setValue(100 if stats.indexed_files > 0 else 0)
                err = f" | Error: {snap.last_error}" if snap.last_error else ""
                self.index_status_label.setText(
                    f"Job: {snap.status} | Scanned: {snap.files_scanned} | "
                    f"Failed: {stats.failed_files} | Needs OCR: {stats.needs_ocr_files}{err}"
                )

            embedded = max(0, stats.total_chunks - stats.pending_embeddings)
            self.metrics_label.setText(
                f"Indexed Files: {stats.indexed_files}   |   "
                f"Chunks: {stats.total_chunks} ({embedded} embedded)"
            )
        finally:
            self._syncing_controls = False
