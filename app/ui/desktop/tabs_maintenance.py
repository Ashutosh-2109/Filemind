"""Maintenance tabs: Duplicates & Similar, Virtual Topics & Organization, Health & Audit."""

from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore, QtWidgets

from app.core.approval import ApprovalDeniedError
from app.core.path_guard import PathSecurityError
from app.duplicate_detection.detector import ExactDuplicateReport, SimilarDocumentPair
from app.indexing.profiler import FolderProfileReport, format_profile_report
from app.topic_organization.organizer import OrganizationExecutionResult, OrganizationPlan
from app.ui.desktop.widgets import configure_readonly_table, format_bytes, populate_table
from app.ui.desktop.workers import BackgroundTaskRunner
from app.ui.service import WorkspaceService


class DuplicatesTab(QtWidgets.QWidget):
    """Exact SHA-256 and semantic near-duplicate inspection with Recycle Bin gating."""

    workspace_dirty = QtCore.Signal()

    def __init__(
        self,
        service: WorkspaceService,
        runner: BackgroundTaskRunner,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.service = service
        self.runner = runner
        self._similar_pairs: list[SimilarDocumentPair] = []

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        top = QtWidgets.QHBoxLayout()
        header = QtWidgets.QLabel("Duplicate & Similar Document Detection")
        header.setObjectName("SectionTitle")
        self.scan_btn = QtWidgets.QPushButton("Scan Index for Duplicates & Similar")
        self.scan_btn.setObjectName("PrimaryButton")
        self.scan_btn.clicked.connect(self.run_scan)
        self.recycle_btn = QtWidgets.QPushButton("Move Selected to Recycle Bin...")
        self.recycle_btn.setObjectName("DangerButton")
        self.recycle_btn.setEnabled(False)
        self.recycle_btn.clicked.connect(self._on_recycle_selected)
        top.addWidget(header)
        top.addStretch(1)
        top.addWidget(self.recycle_btn)
        top.addWidget(self.scan_btn)
        layout.addLayout(top)

        self.summary_label = QtWidgets.QLabel(
            "Click 'Scan Index for Duplicates & Similar' to inspect SHA-256 and semantic pairs."
        )
        self.summary_label.setObjectName("MutedLabel")
        layout.addWidget(self.summary_label)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)

        self.exact_tree = QtWidgets.QTreeWidget()
        self.exact_tree.setHeaderLabels(["Exact Duplicate Group / File", "Size", "Full Path"])
        self.exact_tree.itemSelectionChanged.connect(self.refresh_policy_state)
        splitter.addWidget(self.exact_tree)

        bottom = QtWidgets.QWidget()
        bottom_layout = QtWidgets.QVBoxLayout(bottom)
        bottom_layout.setContentsMargins(0, 4, 0, 0)
        sim_lbl = QtWidgets.QLabel("Semantically Similar Document Pairs")
        sim_lbl.setObjectName("SectionTitle")
        bottom_layout.addWidget(sim_lbl)

        self.similar_table = QtWidgets.QTableWidget()
        configure_readonly_table(
            self.similar_table, ["File A", "File B", "Similarity", "Common Terms"]
        )
        self.similar_table.itemSelectionChanged.connect(self._on_similar_selected)
        bottom_layout.addWidget(self.similar_table, stretch=1)

        self.overlap_text = QtWidgets.QPlainTextEdit()
        self.overlap_text.setReadOnly(True)
        self.overlap_text.setMaximumHeight(120)
        self.overlap_text.setPlaceholderText(
            "Select a semantically similar pair above to inspect overlapping chunk excerpts."
        )
        bottom_layout.addWidget(self.overlap_text)
        splitter.addWidget(bottom)
        splitter.setSizes([240, 300])

        layout.addWidget(splitter, stretch=1)

    @QtCore.Slot()
    def run_scan(self) -> None:
        self.scan_btn.setEnabled(False)
        self.runner.submit(
            self.service.get_duplicates,
            on_success=self._on_scan_results,
            on_error=self._on_scan_error,
        )

    def _on_scan_results(
        self, payload: tuple[ExactDuplicateReport, list[SimilarDocumentPair]]
    ) -> None:
        self.scan_btn.setEnabled(True)
        exact, similar = payload
        self._similar_pairs = similar

        self.summary_label.setText(
            f"Exact groups: {len(exact.groups)} ({format_bytes(exact.total_reclaimable_bytes)} reclaimable)  |  "
            f"Semantic near-duplicate pairs: {len(similar)}  |  Nothing deleted automatically."
        )

        self.exact_tree.clear()
        for idx, grp in enumerate(exact.groups, start=1):
            root_item = QtWidgets.QTreeWidgetItem(
                [
                    f"Group {idx} ({len(grp.files)} files, SHA {grp.sha256[:12]}...)",
                    format_bytes(grp.file_size_bytes),
                    f"Reclaimable: {format_bytes(grp.reclaimable_bytes)}",
                ]
            )
            for frec in grp.files:
                child = QtWidgets.QTreeWidgetItem(
                    [frec.filename, format_bytes(frec.size_bytes), frec.path]
                )
                child.setData(0, QtCore.Qt.ItemDataRole.UserRole, frec.path)
                root_item.addChild(child)
            self.exact_tree.addTopLevelItem(root_item)
            root_item.setExpanded(True)
        self.exact_tree.resizeColumnToContents(0)

        rows = [
            [
                pair.file_a.filename,
                pair.file_b.filename,
                f"{pair.doc_similarity:.3f}",
                ", ".join(pair.common_topics) if pair.common_topics else "semantic overlap",
            ]
            for pair in similar
        ]
        populate_table(self.similar_table, rows, row_data=similar)
        self.overlap_text.clear()
        self.refresh_policy_state()

    def _on_scan_error(self, err: str) -> None:
        self.scan_btn.setEnabled(True)
        QtWidgets.QMessageBox.critical(self, "Duplicate Scan Error", err)

    def refresh_policy_state(self) -> None:
        item = self.exact_tree.currentItem()
        selected_path = item.data(0, QtCore.Qt.ItemDataRole.UserRole) if item else None
        can_delete = bool(selected_path) and not self.service.approval_gate.read_only
        self.recycle_btn.setEnabled(can_delete)

    @QtCore.Slot()
    def _on_recycle_selected(self) -> None:
        item = self.exact_tree.currentItem()
        if item is None:
            return
        target_path = item.data(0, QtCore.Qt.ItemDataRole.UserRole)
        if not target_path:
            return
        answer = QtWidgets.QMessageBox.question(
            self,
            "Confirm Move to Windows Recycle Bin",
            f"Move this duplicate file to the Windows Recycle Bin?\n\n{target_path}",
            QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        try:
            self.service.safe_delete_with_confirmation(
                target_path, reason="Desktop UI duplicate cleanup"
            )
        except (ApprovalDeniedError, PathSecurityError, OSError) as exc:
            QtWidgets.QMessageBox.warning(self, "Cleanup Blocked / Failed", str(exc))
            return
        self.workspace_dirty.emit()
        self.run_scan()

    @QtCore.Slot()
    def _on_similar_selected(self) -> None:
        row = self.similar_table.currentRow()
        if row < 0 or row >= len(self._similar_pairs):
            self.overlap_text.clear()
            return
        pair = self._similar_pairs[row]
        lines = [
            f"{pair.file_a.path}  <->  {pair.file_b.path}  (similarity={pair.doc_similarity:.3f})"
        ]
        for ov in pair.overlapping_sections[:5]:
            lines.append(
                f"- [{ov.section_a or 'chunk'} vs {ov.section_b or 'chunk'} | {ov.similarity:.2f}] {ov.snippet_a}"
            )
        self.overlap_text.setPlainText("\n".join(lines))


class TopicsTab(QtWidgets.QWidget):
    """Virtual topic clustering plus explicit approval-gated physical folder moves."""

    workspace_dirty = QtCore.Signal()

    def __init__(
        self,
        service: WorkspaceService,
        runner: BackgroundTaskRunner,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.service = service
        self.runner = runner
        self._pending_plan: OrganizationPlan | None = None

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        header = QtWidgets.QLabel("Virtual Topic Collections & Approval-Gated Organization")
        header.setObjectName("SectionTitle")
        layout.addWidget(header)

        # Clustering controls
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(QtWidgets.QLabel("Method:"))
        self.method_combo = QtWidgets.QComboBox()
        self.method_combo.addItems(["auto", "hdbscan", "kmeans", "agglomerative"])
        bar.addWidget(self.method_combo)

        bar.addWidget(QtWidgets.QLabel("K:"))
        self.k_spin = QtWidgets.QSpinBox()
        self.k_spin.setRange(2, 20)
        self.k_spin.setValue(3)
        bar.addWidget(self.k_spin)

        self.llm_label_check = QtWidgets.QCheckBox("Use Qwen 2.5 Labels")
        self.llm_label_check.setChecked(True)
        bar.addWidget(self.llm_label_check)

        self.cluster_btn = QtWidgets.QPushButton("Build Virtual Topic Collections")
        self.cluster_btn.setObjectName("PrimaryButton")
        self.cluster_btn.clicked.connect(self.build_topics)
        bar.addWidget(self.cluster_btn)
        bar.addStretch(1)
        layout.addLayout(bar)

        self.topics_tree = QtWidgets.QTreeWidget()
        self.topics_tree.setHeaderLabels(["Topic / Document", "Info", "Path"])
        layout.addWidget(self.topics_tree, stretch=1)

        # Optional Physical Move Organization Card
        org_card = QtWidgets.QFrame()
        org_card.setObjectName("CardFrame")
        org_layout = QtWidgets.QVBoxLayout(org_card)
        org_layout.setContentsMargins(10, 10, 10, 10)
        org_title = QtWidgets.QLabel("Optional Physical Move Plan (Requires Read-Only OFF)")
        org_title.setObjectName("SectionTitle")
        org_layout.addWidget(org_title)

        self.org_policy_note = QtWidgets.QLabel("")
        self.org_policy_note.setObjectName("MutedLabel")
        org_layout.addWidget(self.org_policy_note)

        target_row = QtWidgets.QHBoxLayout()
        self.target_dir_edit = QtWidgets.QLineEdit()
        self.target_dir_edit.setPlaceholderText("Target folder inside approved roots...")
        self.pick_target_btn = QtWidgets.QPushButton("Browse...")
        self.pick_target_btn.clicked.connect(self._on_pick_target)
        self.preview_plan_btn = QtWidgets.QPushButton("Preview Physical Move Plan")
        self.preview_plan_btn.clicked.connect(self._on_preview_plan)
        target_row.addWidget(self.target_dir_edit, stretch=1)
        target_row.addWidget(self.pick_target_btn)
        target_row.addWidget(self.preview_plan_btn)
        org_layout.addLayout(target_row)

        self.plan_table = QtWidgets.QTableWidget()
        configure_readonly_table(self.plan_table, ["Topic", "Source", "Destination"])
        self.plan_table.setMaximumHeight(130)
        org_layout.addWidget(self.plan_table)

        action_row = QtWidgets.QHBoxLayout()
        self.execute_plan_btn = QtWidgets.QPushButton("Approve & Move Files via MCP")
        self.execute_plan_btn.setObjectName("DangerButton")
        self.execute_plan_btn.clicked.connect(self._on_execute_plan)
        self.discard_plan_btn = QtWidgets.QPushButton("Discard Plan")
        self.discard_plan_btn.clicked.connect(self._on_discard_plan)
        action_row.addStretch(1)
        action_row.addWidget(self.discard_plan_btn)
        action_row.addWidget(self.execute_plan_btn)
        org_layout.addLayout(action_row)

        layout.addWidget(org_card)
        self.refresh_view()

    @QtCore.Slot()
    def build_topics(self) -> None:
        method = self.method_combo.currentText()
        k_val = int(self.k_spin.value())
        use_llm = self.llm_label_check.isChecked()
        self.cluster_btn.setEnabled(False)
        self.runner.submit(
            lambda: self.service.build_virtual_topics(
                method=method,  # type: ignore[arg-type]
                n_clusters=k_val,
                use_llm_naming=use_llm,
            ),
            on_success=self._on_topics_built,
            on_error=self._on_topics_error,
        )

    def _on_topics_built(self, _report: object) -> None:
        self.cluster_btn.setEnabled(True)
        self.refresh_view()
        self.workspace_dirty.emit()

    def _on_topics_error(self, err: str) -> None:
        self.cluster_btn.setEnabled(True)
        QtWidgets.QMessageBox.critical(self, "Topic Clustering Error", err)

    def refresh_view(self) -> None:
        topics = self.service.store.list_virtual_topics()
        self.topics_tree.clear()
        for t in topics:
            kw = ", ".join(t.keywords) if t.keywords else "-"
            root_item = QtWidgets.QTreeWidgetItem(
                [f"{t.name} ({t.doc_count} files)", f"{t.method}", f"Keywords: {kw}"]
            )
            for frec in self.service.store.get_files_in_topic(t.id):
                root_item.addChild(
                    QtWidgets.QTreeWidgetItem(
                        [frec.filename, format_bytes(frec.size_bytes), frec.path]
                    )
                )
            self.topics_tree.addTopLevelItem(root_item)
            root_item.setExpanded(True)
        self.topics_tree.resizeColumnToContents(0)

        if not self.target_dir_edit.text().strip() and self.service.approved_roots:
            self.target_dir_edit.setText(
                str(self.service.approved_roots[0] / "organized_topics")
            )
        self._update_org_buttons(has_topics=bool(topics))

    def _update_org_buttons(self, *, has_topics: bool | None = None) -> None:
        if has_topics is None:
            has_topics = bool(self.service.store.list_virtual_topics())
        ro = self.service.approval_gate.read_only
        if ro:
            self.org_policy_note.setText(
                "Read-Only mode is active. Turn off Read-Only Safety Mode in the sidebar to preview or execute disk moves."
            )
        else:
            self.org_policy_note.setText(
                "Approval-Gated Writes active. Preview exact source -> destination moves below before confirming."
            )
        can_plan = (not ro) and has_topics
        self.target_dir_edit.setEnabled(can_plan)
        self.pick_target_btn.setEnabled(can_plan)
        self.preview_plan_btn.setEnabled(can_plan)
        has_plan = self._pending_plan is not None and bool(self._pending_plan.planned_moves)
        self.execute_plan_btn.setEnabled((not ro) and has_plan)
        self.discard_plan_btn.setEnabled(self._pending_plan is not None)

    @QtCore.Slot()
    def _on_pick_target(self) -> None:
        base = str(self.service.approved_roots[0]) if self.service.approved_roots else str(Path.home())
        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Target Base Folder (Inside Approved Roots)", base
        )
        if chosen:
            self.target_dir_edit.setText(chosen)

    @QtCore.Slot()
    def _on_preview_plan(self) -> None:
        target = self.target_dir_edit.text().strip()
        if not target:
            return
        try:
            plan = self.service.plan_topic_moves(target)
        except (PathSecurityError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid Move Target", str(exc))
            return
        self._pending_plan = plan
        rows = [
            [mv.topic_name, str(mv.source_path), str(mv.destination_path)]
            for mv in plan.planned_moves
        ]
        populate_table(self.plan_table, rows)
        self._update_org_buttons()

    @QtCore.Slot()
    def _on_discard_plan(self) -> None:
        self._pending_plan = None
        populate_table(self.plan_table, [])
        self._update_org_buttons()

    @QtCore.Slot()
    def _on_execute_plan(self) -> None:
        plan = self._pending_plan
        if plan is None:
            return
        answer = QtWidgets.QMessageBox.question(
            self,
            "Confirm Physical File Moves via MCP",
            f"Create {len(plan.directories_to_create)} folder(s) and move "
            f"{len(plan.planned_moves)} file(s) under:\n{plan.target_base_dir}?",
            QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        self.execute_plan_btn.setEnabled(False)
        self.runner.submit(
            lambda: self.service.execute_topic_moves_with_confirmation(plan),
            on_success=self._on_execute_done,
            on_error=self._on_execute_err,
        )

    def _on_execute_done(self, res: OrganizationExecutionResult) -> None:
        self._pending_plan = None
        populate_table(self.plan_table, [])
        self.refresh_view()
        self.workspace_dirty.emit()
        msg = f"Created {res.directories_created} directories and moved {res.files_moved} files."
        if res.failures:
            msg += "\n\nFailures:\n" + "\n".join(res.failures)
        QtWidgets.QMessageBox.information(self, "Organization Complete", msg)

    def _on_execute_err(self, err: str) -> None:
        self._update_org_buttons()
        QtWidgets.QMessageBox.critical(self, "Organization Error", err)


class HealthAuditTab(QtWidgets.QWidget):
    """Read-only FolderProfiler dry-run, flagged/failed files, and security audit log."""

    def __init__(
        self,
        service: WorkspaceService,
        runner: BackgroundTaskRunner,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.service = service
        self.runner = runner

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        # Dry-run profiler card
        prof_card = QtWidgets.QFrame()
        prof_card.setObjectName("CardFrame")
        prof_layout = QtWidgets.QVBoxLayout(prof_card)
        prof_layout.setContentsMargins(10, 10, 10, 10)
        prof_top = QtWidgets.QHBoxLayout()
        prof_title = QtWidgets.QLabel("Dry-Run Folder Inventory Profiler (Read-Only Stat Scan)")
        prof_title.setObjectName("SectionTitle")
        self.profile_btn = QtWidgets.QPushButton("Profile Approved Folders (No Content Reads)")
        self.profile_btn.setObjectName("PrimaryButton")
        self.profile_btn.clicked.connect(self.run_profile)
        prof_top.addWidget(prof_title)
        prof_top.addStretch(1)
        prof_top.addWidget(self.profile_btn)
        prof_layout.addLayout(prof_top)

        self.profile_summary_label = QtWidgets.QLabel(
            "Estimates supported/unsupported files, oversized docs, cloud placeholders, and vector size before indexing."
        )
        self.profile_summary_label.setObjectName("MutedLabel")
        prof_layout.addWidget(self.profile_summary_label)

        self.profile_output = QtWidgets.QPlainTextEdit()
        self.profile_output.setReadOnly(True)
        self.profile_output.setMaximumHeight(165)
        prof_layout.addWidget(self.profile_output)
        layout.addWidget(prof_card)

        # Flagged files row
        flag_top = QtWidgets.QHBoxLayout()
        self.failed_title = QtWidgets.QLabel("Flagged Files (0)")
        self.failed_title.setObjectName("SectionTitle")
        self.retry_failed_btn = QtWidgets.QPushButton("Retry Failed Files")
        self.retry_failed_btn.clicked.connect(self._on_retry_failed)
        flag_top.addWidget(self.failed_title)
        flag_top.addStretch(1)
        flag_top.addWidget(self.retry_failed_btn)
        layout.addLayout(flag_top)

        self.failed_table = QtWidgets.QTableWidget()
        configure_readonly_table(
            self.failed_table, ["Status", "Filename", "Retries", "Reason", "Path"]
        )
        self.failed_table.setMaximumHeight(130)
        layout.addWidget(self.failed_table)

        # Audit log row
        audit_top = QtWidgets.QHBoxLayout()
        audit_title = QtWidgets.QLabel("Recent Security Audit Log")
        audit_title.setObjectName("SectionTitle")
        self.refresh_audit_btn = QtWidgets.QPushButton("Refresh Log")
        self.refresh_audit_btn.clicked.connect(self.refresh_view)
        audit_top.addWidget(audit_title)
        audit_top.addStretch(1)
        audit_top.addWidget(self.refresh_audit_btn)
        layout.addLayout(audit_top)

        self.audit_table = QtWidgets.QTableWidget()
        configure_readonly_table(
            self.audit_table,
            ["Time (UTC)", "Actor", "Operation", "Approval", "Outcome", "Source", "Destination"],
        )
        layout.addWidget(self.audit_table, stretch=1)

        self.refresh_view()

    @QtCore.Slot()
    def run_profile(self) -> None:
        if not self.service.approved_roots:
            QtWidgets.QMessageBox.information(
                self, "No Approved Folders", "Add at least one approved folder first."
            )
            return
        self.profile_btn.setEnabled(False)
        self.profile_summary_label.setText("Profiling approved roots (stat-only)...")
        self.runner.submit(
            self.service.profile_workspace,
            on_success=self._on_profile_done,
            on_error=self._on_profile_err,
        )

    def _on_profile_done(self, report: FolderProfileReport) -> None:
        self.profile_btn.setEnabled(bool(self.service.approved_roots))
        self.profile_summary_label.setText(
            f"Seen: {report.total_files_seen:,} | Indexable: {report.supported_files:,} | "
            f"Unsupported: {report.unsupported_files:,} | Oversized: {report.oversized_supported_files:,} | "
            f"Est. Vectors (float16): ~{report.estimated_vectors_f16_mb} MB"
        )
        self.profile_output.setPlainText(format_profile_report(report))

    def _on_profile_err(self, err: str) -> None:
        self.profile_btn.setEnabled(bool(self.service.approved_roots))
        self.profile_summary_label.setText(f"Profile error: {err}")

    @QtCore.Slot()
    def _on_retry_failed(self) -> None:
        if not self.service.approved_roots:
            return
        self.service.start_indexing(background=True, force_retry_failed=True)
        self.refresh_view()

    def refresh_view(self) -> None:
        self.profile_btn.setEnabled(bool(self.service.approved_roots))

        failed = self.service.get_failed_files()
        self.failed_title.setText(f"Flagged Files ({len(failed)})")
        self.retry_failed_btn.setEnabled(bool(failed) and bool(self.service.approved_roots))
        populate_table(
            self.failed_table,
            [
                [
                    f.status,
                    f.filename,
                    str(f.retry_count),
                    f.error_message or "",
                    f.path,
                ]
                for f in failed
            ],
        )

        entries = self.service.get_audit_entries(limit=40)
        populate_table(
            self.audit_table,
            [
                [
                    e.timestamp_utc,
                    e.actor,
                    e.operation,
                    e.approval_status,
                    e.outcome,
                    e.source_path,
                    e.destination_path or "",
                ]
                for e in entries
            ],
        )
