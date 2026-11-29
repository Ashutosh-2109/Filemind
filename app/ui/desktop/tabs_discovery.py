"""Chat Assistant and Hybrid Search & Preview tabs for Filemind PySide6 UI."""

from __future__ import annotations

import html
from pathlib import Path

from PySide6 import QtCore, QtWidgets

from app.agent.orchestrator import AgentResponse
from app.core.path_guard import PathSecurityError
from app.filesystem.preview import DocumentPreview
from app.retrieval.hybrid import HybridSearchResult
from app.ui.desktop.widgets import configure_readonly_table, populate_table
from app.ui.desktop.workers import BackgroundTaskRunner
from app.ui.service import WorkspaceService


class ChatTab(QtWidgets.QWidget):
    """Conversational AI file discovery tab with explicit approval confirmation."""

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

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        header = QtWidgets.QLabel("Conversational File Discovery")
        header.setObjectName("SectionTitle")
        layout.addWidget(header)

        self.transcript_browser = QtWidgets.QTextBrowser()
        self.transcript_browser.setOpenExternalLinks(False)
        layout.addWidget(self.transcript_browser, stretch=1)

        # Explicit pending-mutation confirmation banner
        self.confirm_banner = QtWidgets.QFrame()
        self.confirm_banner.setObjectName("ConfirmBanner")
        banner_layout = QtWidgets.QHBoxLayout(self.confirm_banner)
        banner_layout.setContentsMargins(10, 8, 10, 8)
        self.confirm_label = QtWidgets.QLabel("")
        self.confirm_label.setWordWrap(True)
        self.approve_btn = QtWidgets.QPushButton("Approve & Execute")
        self.approve_btn.setObjectName("PrimaryButton")
        self.approve_btn.clicked.connect(lambda: self.send_query("confirm"))
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.clicked.connect(lambda: self.send_query("cancel"))
        banner_layout.addWidget(self.confirm_label, stretch=1)
        banner_layout.addWidget(self.approve_btn)
        banner_layout.addWidget(self.cancel_btn)
        self.confirm_banner.setVisible(False)
        layout.addWidget(self.confirm_banner)

        # Optional last-turn document excerpt box
        self.preview_label = QtWidgets.QLabel("")
        self.preview_label.setObjectName("MutedLabel")
        self.preview_box = QtWidgets.QPlainTextEdit()
        self.preview_box.setReadOnly(True)
        self.preview_box.setMaximumHeight(150)
        self.preview_label.setVisible(False)
        self.preview_box.setVisible(False)
        layout.addWidget(self.preview_label)
        layout.addWidget(self.preview_box)

        # Quick starter prompts
        chips = QtWidgets.QHBoxLayout()
        for label, prompt in (
            ("Recent Files", "Show my most recent files"),
            ("Find Duplicates", "Find duplicate files in this workspace"),
            ("Virtual Topics", "Organize my files into virtual topics"),
        ):
            btn = QtWidgets.QPushButton(label)
            btn.clicked.connect(lambda _=False, p=prompt: self.send_query(p))
            chips.addWidget(btn)
        chips.addStretch(1)
        layout.addLayout(chips)

        # Input row
        input_row = QtWidgets.QHBoxLayout()
        self.input_edit = QtWidgets.QLineEdit()
        self.input_edit.setPlaceholderText(
            "Ask Filemind (e.g., 'Find PDFs about RAG', 'Open the second one')..."
        )
        self.input_edit.returnPressed.connect(self._on_submit_input)
        self.send_btn = QtWidgets.QPushButton("Send")
        self.send_btn.setObjectName("PrimaryButton")
        self.send_btn.clicked.connect(self._on_submit_input)
        input_row.addWidget(self.input_edit, stretch=1)
        input_row.addWidget(self.send_btn)
        layout.addLayout(input_row)

        self.refresh_view()

    @QtCore.Slot()
    def _on_submit_input(self) -> None:
        text = self.input_edit.text().strip()
        if not text:
            return
        self.input_edit.clear()
        self.send_query(text)

    def send_query(self, text: str) -> None:
        clean = text.strip()
        if not clean:
            return
        self.send_btn.setEnabled(False)
        self.input_edit.setEnabled(False)
        self.runner.submit(
            self.service.chat,
            clean,
            on_success=self._on_chat_success,
            on_error=self._on_chat_error,
        )

    def _on_chat_success(self, resp: AgentResponse) -> None:
        self.send_btn.setEnabled(True)
        self.input_edit.setEnabled(True)
        self.refresh_view(last_resp=resp)
        self.workspace_dirty.emit()

    def _on_chat_error(self, err: str) -> None:
        self.send_btn.setEnabled(True)
        self.input_edit.setEnabled(True)
        QtWidgets.QMessageBox.critical(self, "Chat Error", err)

    def refresh_view(self, *, last_resp: AgentResponse | None = None) -> None:
        """Render escaped conversation messages and confirmation banner."""
        blocks: list[str] = []
        messages = self.service.orchestrator.state.messages
        if not messages:
            blocks.append(
                "<p style='color:#8b949e;'>Add and index a folder on the left, "
                "then ask questions about your documents here.</p>"
            )
        for msg in messages:
            role = msg.get("role", "assistant")
            raw_content = html.escape(str(msg.get("content", ""))).replace("\n", "<br>")
            if role == "user":
                blocks.append(
                    "<div style='margin:6px 0; padding:8px 10px; "
                    "background:#182438; border-radius:6px;'>"
                    "<b style='color:#79c0ff;'>You:</b><br>"
                    f"{raw_content}</div>"
                )
            else:
                blocks.append(
                    "<div style='margin:6px 0; padding:8px 10px; "
                    "background:#151c27; border:1px solid #263041; border-radius:6px;'>"
                    "<b style='color:#3fb950;'>Filemind:</b><br>"
                    f"{raw_content}</div>"
                )

        self.transcript_browser.setHtml("".join(blocks))
        bar = self.transcript_browser.verticalScrollBar()
        bar.setValue(bar.maximum())

        state = self.service.orchestrator.state
        if state.pending_action is not None:
            act = state.pending_action
            dest = f" -> {act.destination_path}" if act.destination_path else ""
            self.confirm_label.setText(
                f"Confirmation required: [{act.operation}] {act.source_path}{dest}"
            )
            self.confirm_banner.setVisible(True)
        elif state.pending_organization_plan is not None:
            plan = state.pending_organization_plan
            self.confirm_label.setText(
                f"Confirmation required: Move {len(plan.planned_moves)} files into "
                f"{plan.target_base_dir}"
            )
            self.confirm_banner.setVisible(True)
        else:
            self.confirm_banner.setVisible(False)

        if last_resp and last_resp.previews:
            prev = last_resp.previews[0]
            self.preview_label.setText(
                f"Excerpt Preview: {prev.filename} ({prev.section_label or 'Document'})"
            )
            self.preview_box.setPlainText(prev.content)
            self.preview_label.setVisible(True)
            self.preview_box.setVisible(True)
        elif last_resp is not None:
            self.preview_label.setVisible(False)
            self.preview_box.setVisible(False)


class SearchPreviewTab(QtWidgets.QWidget):
    """Hybrid search table paired with live document section/page preview."""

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
        self._results: list[HybridSearchResult] = []
        self._preview_seq = 0

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        header = QtWidgets.QLabel("Hybrid Search & Document Previews")
        header.setObjectName("SectionTitle")
        layout.addWidget(header)

        # Controls bar
        controls = QtWidgets.QHBoxLayout()
        self.query_edit = QtWidgets.QLineEdit()
        self.query_edit.setPlaceholderText("Search query (e.g., B+ tree, embeddings, traps)...")
        self.query_edit.returnPressed.connect(self.run_search)
        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItems(["hybrid", "keyword", "semantic"])
        self.ext_combo = QtWidgets.QComboBox()
        self.ext_combo.addItems(
            ["All Types", ".pdf", ".docx", ".pptx", ".xlsx", ".md", ".txt", ".py"]
        )
        self.rerank_checkbox = QtWidgets.QCheckBox("Rerank")
        self.search_btn = QtWidgets.QPushButton("Search")
        self.search_btn.setObjectName("PrimaryButton")
        self.search_btn.clicked.connect(self.run_search)

        controls.addWidget(self.query_edit, stretch=1)
        controls.addWidget(self.mode_combo)
        controls.addWidget(self.ext_combo)
        controls.addWidget(self.rerank_checkbox)
        controls.addWidget(self.search_btn)
        layout.addLayout(controls)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)

        # Left: results table
        self.results_table = QtWidgets.QTableWidget()
        configure_readonly_table(
            self.results_table, ["#", "Filename", "Type", "Section", "Score", "Snippet"]
        )
        self.results_table.itemSelectionChanged.connect(self._on_selection_changed)
        splitter.addWidget(self.results_table)

        # Right: preview pane
        preview_widget = QtWidgets.QWidget()
        prev_layout = QtWidgets.QVBoxLayout(preview_widget)
        prev_layout.setContentsMargins(8, 0, 0, 0)
        self.preview_header = QtWidgets.QLabel("Select a result to inspect its text or PDF page.")
        self.preview_header.setWordWrap(True)
        self.preview_header.setObjectName("MutedLabel")
        self.preview_text = QtWidgets.QPlainTextEdit()
        self.preview_text.setReadOnly(True)
        self.open_win_btn = QtWidgets.QPushButton("Open in Windows Default App")
        self.open_win_btn.setEnabled(False)
        self.open_win_btn.clicked.connect(self._on_open_in_windows)
        prev_layout.addWidget(self.preview_header)
        prev_layout.addWidget(self.preview_text, stretch=1)
        prev_layout.addWidget(self.open_win_btn)
        splitter.addWidget(preview_widget)
        splitter.setSizes([540, 420])

        layout.addWidget(splitter, stretch=1)

    @QtCore.Slot()
    def run_search(self) -> None:
        query = self.query_edit.text().strip()
        if not query:
            return
        ext_val = self.ext_combo.currentText()
        exts = None if ext_val == "All Types" else [ext_val]
        mode = self.mode_combo.currentText()
        rerank = self.rerank_checkbox.isChecked()
        self.search_btn.setEnabled(False)
        self.runner.submit(
            lambda: self.service.search(
                query,
                mode=mode,  # type: ignore[arg-type]
                extensions=exts,
                use_reranker=rerank,
                limit=15,
            ),
            on_success=self._on_search_results,
            on_error=self._on_search_error,
        )

    def _on_search_results(self, hits: list[HybridSearchResult]) -> None:
        self.search_btn.setEnabled(True)
        self._results = hits
        rows = [
            [
                str(idx),
                h.filename,
                h.ext,
                h.page_or_section or "-",
                f"{h.score:.4f}",
                h.snippet.replace("\n", " ")[:110],
            ]
            for idx, h in enumerate(hits, start=1)
        ]
        populate_table(self.results_table, rows, row_data=hits)
        if not hits:
            self.preview_header.setText("No matching documents found.")
            self.preview_text.clear()
            self.open_win_btn.setEnabled(False)
        else:
            self.results_table.selectRow(0)

    def _on_search_error(self, err: str) -> None:
        self.search_btn.setEnabled(True)
        QtWidgets.QMessageBox.critical(self, "Search Error", err)

    def _selected_hit(self) -> HybridSearchResult | None:
        row = self.results_table.currentRow()
        if row < 0 or row >= len(self._results):
            return None
        return self._results[row]

    @QtCore.Slot()
    def _on_selection_changed(self) -> None:
        hit = self._selected_hit()
        if hit is None:
            self.open_win_btn.setEnabled(False)
            return
        self.open_win_btn.setEnabled(True)
        self._preview_seq += 1
        seq = self._preview_seq
        self.preview_header.setText(
            f"Loading preview: {hit.filename} ({hit.page_or_section or 'Document'})..."
        )
        self.runner.submit(
            lambda: self.service.preview_document(
                hit.path, section_label=hit.page_or_section
            ),
            on_success=lambda prev: self._apply_preview(seq, hit, prev),
            on_error=lambda err: self._apply_preview_error(seq, err),
        )

    def _apply_preview(
        self, seq: int, hit: HybridSearchResult, prev: DocumentPreview
    ) -> None:
        if seq != self._preview_seq:
            return
        self.preview_header.setText(
            f"{prev.filename}  |  {prev.section_label or 'Excerpt'}  |  {Path(hit.path)}"
        )
        self.preview_text.setPlainText(prev.content)

    def _apply_preview_error(self, seq: int, err: str) -> None:
        if seq != self._preview_seq:
            return
        self.preview_header.setText(f"Preview unavailable: {err}")
        self.preview_text.clear()

    @QtCore.Slot()
    def _on_open_in_windows(self) -> None:
        hit = self._selected_hit()
        if hit is None:
            return
        try:
            res = self.service.open_document(hit.path, section_label=hit.page_or_section)
            if not res.opened:
                QtWidgets.QMessageBox.warning(self, "Open Document", res.message)
        except PathSecurityError as exc:
            QtWidgets.QMessageBox.warning(self, "Blocked by PathGuard", str(exc))
        self.workspace_dirty.emit()
