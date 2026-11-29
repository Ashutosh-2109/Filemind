"""Offscreen PySide6 desktop UI tests for Milestone 8."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Sequence

# Must be set before importing PySide6 QtWidgets so tests run headlessly cleanly.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets

from app.core.config import (
    FilemindConfig,
    IndexingConfig,
    RetrievalConfig,
    SecurityConfig,
    StorageConfig,
)
from app.ui.desktop.main_window import FilemindMainWindow
from app.ui.desktop.theme import apply_dark_theme
from app.ui.desktop_app import build_desktop_app
from app.ui.service import WorkspaceService


class _DesktopFakeEmbedder:
    model_name = "test-desktop-4d"
    dimension = 4

    @staticmethod
    def _encode(text: str) -> np.ndarray:
        low = text.casefold()
        vec = np.array(
            [
                float("rag" in low or "retrieval" in low),
                float("dbms" in low or "btree" in low or "sql" in low),
                float("python" in low or "qt" in low),
                1.0,
            ],
            dtype=np.float32,
        )
        return vec / np.linalg.norm(vec)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 4), dtype=np.float32)
        return np.vstack([self._encode(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode(query)


class _OfflineLLMStub:
    def is_available(self) -> bool:
        return False

    def generate_chat(self, *args: object, **kwargs: object) -> str:
        raise RuntimeError("Offline test stub")


def _get_qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None or not isinstance(app, QtWidgets.QApplication):
        app = QtWidgets.QApplication([])
    apply_dark_theme(app)
    return app


def _pump_until(
    app: QtWidgets.QApplication,
    predicate: object,
    *,
    timeout: float = 10.0,
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents(QtCore.QEventLoop.ProcessEventsFlag.AllEvents, 50)
        if callable(predicate) and predicate():
            return
        time.sleep(0.02)
    raise AssertionError("Timed out waiting for Qt async UI condition.")


def _make_service(tmp_path: Path) -> WorkspaceService:
    cfg = FilemindConfig(
        project_root=Path(__file__).resolve().parents[1],
        approved_roots=(),
        security=SecurityConfig(read_only=True),
        storage=StorageConfig(
            database_path=tmp_path / "filemind.db",
            vector_store_dir=tmp_path / "vec",
            logs_dir=tmp_path / "logs",
        ),
        indexing=IndexingConfig(),
        retrieval=RetrievalConfig(embedding_model="test-desktop-4d", embedding_dim=4),
    )
    svc = WorkspaceService(cfg, local_config_path=tmp_path / "local_settings.yaml")
    svc.embedder = _DesktopFakeEmbedder()  # type: ignore[assignment]
    svc.llm_client = _OfflineLLMStub()  # type: ignore[assignment]
    return svc


def test_desktop_window_indexing_search_preview_and_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _get_qapp()
    corpus = tmp_path / "study_docs"
    corpus.mkdir()
    (corpus / "rag_notes.md").write_text(
        "RAG retrieval combines FTS5 keyword matches and vector search.", encoding="utf-8"
    )
    (corpus / "rag_copy.md").write_text(
        "RAG retrieval combines FTS5 keyword matches and vector search.", encoding="utf-8"
    )
    (corpus / "dbms_guide.md").write_text(
        "DBMS indexing uses B-trees and SQL transactions.", encoding="utf-8"
    )

    svc = _make_service(tmp_path)
    window = FilemindMainWindow(svc, enable_tray=False)
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getExistingDirectory",
        lambda *_args, **_kwargs: str(corpus),
    )

    try:
        # 1. Approve folder via native dialog hook
        window.sidebar.browse_btn.click()
        assert window.sidebar.roots_list.count() == 1
        assert "READ-ONLY" in window.sidebar.policy_badge.text()

        # 2. Run background indexing and wait for timer refresh
        window.sidebar.start_index_btn.click()
        _pump_until(
            app,
            lambda: "Indexed Files: 3" in window.sidebar.metrics_label.text(),
        )

        # 3. Search & async document preview
        window.tabs.setCurrentWidget(window.search_tab)
        window.search_tab.query_edit.setText("RAG retrieval")
        window.search_tab.search_btn.click()
        _pump_until(app, lambda: window.search_tab.results_table.rowCount() >= 1)
        _pump_until(
            app,
            lambda: "FTS5 keyword matches" in window.search_tab.preview_text.toPlainText(),
        )
        assert window.search_tab.open_win_btn.isEnabled()

        # 4. Async conversational query in Chat tab
        window.tabs.setCurrentWidget(window.chat_tab)
        window.chat_tab.input_edit.setText("Find documents about DBMS")
        window.chat_tab.send_btn.click()
        _pump_until(
            app,
            lambda: "dbms_guide.md" in window.chat_tab.transcript_browser.toPlainText(),
        )
    finally:
        window.shutdown()
        window.close()
        app.processEvents()


def test_desktop_duplicates_topics_profiler_and_policy_gating(tmp_path: Path) -> None:
    app = _get_qapp()
    corpus = tmp_path / "workspace"
    corpus.mkdir()
    (corpus / "alpha.txt").write_text("Python PySide6 desktop signals.", encoding="utf-8")
    (corpus / "alpha_dup.txt").write_text("Python PySide6 desktop signals.", encoding="utf-8")
    (corpus / "dbms.txt").write_text("DBMS SQL relational tables.", encoding="utf-8")

    svc = _make_service(tmp_path)
    svc.configure_workspace([str(corpus)], read_only=True, persist=False)
    svc.start_indexing(background=False)

    window = FilemindMainWindow(svc, enable_tray=False)
    try:
        # 1. Duplicates tab detects exact SHA-256 duplicate group while keeping Recycle disabled
        window.tabs.setCurrentWidget(window.duplicates_tab)
        window.duplicates_tab.scan_btn.click()
        _pump_until(app, lambda: window.duplicates_tab.exact_tree.topLevelItemCount() == 1)
        group_item = window.duplicates_tab.exact_tree.topLevelItem(0)
        assert group_item is not None and group_item.childCount() == 2
        window.duplicates_tab.exact_tree.setCurrentItem(group_item.child(0))
        assert window.duplicates_tab.recycle_btn.isEnabled() is False

        # 2. Virtual topics tab clusters without modifying disk
        window.tabs.setCurrentWidget(window.topics_tab)
        window.topics_tab.llm_label_check.setChecked(False)
        window.topics_tab.cluster_btn.click()
        _pump_until(app, lambda: window.topics_tab.topics_tree.topLevelItemCount() >= 1)
        assert window.topics_tab.preview_plan_btn.isEnabled() is False

        # 3. Health & Audit dry-run profiler
        window.tabs.setCurrentWidget(window.health_tab)
        window.health_tab.profile_btn.click()
        _pump_until(
            app,
            lambda: "Indexable supported: 3" in window.health_tab.profile_output.toPlainText(),
        )

        # 4. Toggling Read-Only off unlocks approval-gated UI controls cleanly
        window.sidebar.read_only_checkbox.setChecked(False)
        assert svc.approval_gate.read_only is False
        assert "APPROVAL-GATED" in window.sidebar.policy_badge.text()
        assert window.topics_tab.preview_plan_btn.isEnabled() is True
        assert window.duplicates_tab.recycle_btn.isEnabled() is True
    finally:
        window.shutdown()
        window.close()
        app.processEvents()


def test_desktop_app_factory_and_confirmation_banner(tmp_path: Path) -> None:
    cfg_file = tmp_path / "test_cfg.yaml"
    corpus = tmp_path / "notes"
    corpus.mkdir()
    doc = corpus / "sample.txt"
    doc.write_text("Filemind native desktop confirmation check.", encoding="utf-8")

    cfg_file.write_text(
        "\n".join(
            [
                "security:",
                "  read_only: false",
                "storage:",
                f'  database_path: "{(tmp_path / "fm.db").as_posix()}"',
                f'  vector_store_dir: "{(tmp_path / "vec").as_posix()}"',
                f'  logs_dir: "{(tmp_path / "logs").as_posix()}"',
                "retrieval:",
                '  embedding_model: "test-desktop-4d"',
                "  embedding_dim: 4",
                "",
            ]
        ),
        encoding="utf-8",
    )

    app, window = build_desktop_app(
        [],
        config_path=str(cfg_file),
        approved_roots_override=[str(corpus)],
        enable_tray=False,
    )
    window.service.embedder = _DesktopFakeEmbedder()  # type: ignore[assignment]
    window.service.llm_client = _OfflineLLMStub()  # type: ignore[assignment]
    window.service.configure_workspace([str(corpus)], read_only=False, persist=False)
    window.service.start_indexing(background=False)
    try:
        assert window.service.approved_roots == (corpus.resolve(),)
        assert window.chat_tab.confirm_banner.isVisibleTo(window.chat_tab) is False

        window.chat_tab.input_edit.setText("confirmation check")
        window.chat_tab.send_btn.click()
        _pump_until(
            app,
            lambda: "sample.txt" in window.chat_tab.transcript_browser.toPlainText(),
        )

        window.chat_tab.input_edit.setText("Delete the first document")
        window.chat_tab.send_btn.click()
        _pump_until(
            app,
            lambda: window.chat_tab.confirm_banner.isVisibleTo(window.chat_tab),
        )
        assert "delete" in window.chat_tab.confirm_label.text().casefold()

        window.chat_tab.cancel_btn.click()
        _pump_until(
            app,
            lambda: not window.chat_tab.confirm_banner.isVisibleTo(window.chat_tab),
        )
        assert doc.exists()
    finally:
        window.shutdown()
        window.close()
        app.processEvents()
