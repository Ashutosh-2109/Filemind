"""Tests for Milestone 6: LiveIndexWatcher (watchdog), WorkspaceService, and Streamlit UI smoke check."""

from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from app.core.config import FilemindConfig, IndexingConfig, RetrievalConfig, SecurityConfig, StorageConfig
from app.core.path_guard import PathGuard
from app.indexing.scanner import IncrementalIndexer
from app.indexing.store import IndexStore
from app.indexing.vector_sync import VectorIndexSynchronizer
from app.indexing.watcher import LiveIndexWatcher
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.keyword import FTSKeywordSearcher
from app.retrieval.vector_store import NumpyVectorStore
from app.ui.service import WorkspaceService


class _WatcherFakeEmbedder:
    model_name = "test-watch-4d"
    dimension = 4

    @staticmethod
    def _encode(text: str) -> np.ndarray:
        low = text.casefold()
        v = np.array(
            [
                float("rag" in low or "retrieval" in low),
                float("dbms" in low or "sql" in low),
                float("watchdog" in low or "realtime" in low),
                float("delete" in low or "old" in low),
            ],
            dtype=np.float32,
        )
        if np.linalg.norm(v) == 0.0:
            v[0] = 0.2
        return v / np.linalg.norm(v)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 4), dtype=np.float32)
        return np.vstack([self._encode(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode(query)


def test_live_watchdog_syncs_create_modify_delete_and_ignores_temp_lockfiles(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "watched"
    corpus.mkdir()
    doc_a = corpus / "rag_intro.md"
    doc_b = corpus / "to_delete.txt"
    doc_a.write_text("Initial RAG introduction.", encoding="utf-8")
    doc_b.write_text("Old temporary note to delete.", encoding="utf-8")

    store = IndexStore(tmp_path / "filemind.db")
    guard = PathGuard([corpus])
    embedder = _WatcherFakeEmbedder()
    vs = NumpyVectorStore(tmp_path / "vec", dimension=4, model_name=embedder.model_name)
    indexer = IncrementalIndexer(store, guard)
    syncer = VectorIndexSynchronizer(store, vs, embedder)

    indexer.index_all()
    syncer.sync()

    synced_events: list[int] = []
    synced_signal = threading.Event()

    def on_sync(ev) -> None:
        synced_events.append(ev.paths_count)
        synced_signal.set()

    watcher = LiveIndexWatcher(
        guard,
        indexer,
        syncer,
        debounce_seconds=0.15,
        poll_interval=0.05,
        on_sync=on_sync,
    )
    watcher.start()
    try:
        assert watcher.is_running is True
        time.sleep(0.15)  # allow OS observer thread to arm ReadDirectoryChangesW

        # 1. Create new file, modify doc_a, delete doc_b, and create Office lockfile ~$temp.docx
        (corpus / "realtime_notes.txt").write_text(
            "Watchdog detects realtime edits cleanly.", encoding="utf-8"
        )
        doc_a.write_text("Updated RAG architecture with SQLite FTS5.", encoding="utf-8")
        doc_b.unlink()
        (corpus / "~$ignored.docx").write_bytes(b"office lockfile")

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if (
                store.get_stats().indexed_files == 2
                and len(FTSKeywordSearcher(store).search("realtime")) == 1
                and len(FTSKeywordSearcher(store).search("FTS5")) == 1
                and FTSKeywordSearcher(store).search("Old temporary") == []
            ):
                break
            time.sleep(0.1)

        assert store.get_stats().indexed_files == 2
        assert store.get_stats().deleted_files == 1
        assert len(FTSKeywordSearcher(store).search("realtime")) == 1
        assert len(FTSKeywordSearcher(store).search("FTS5")) == 1
        assert FTSKeywordSearcher(store).search("Old temporary") == []
        # Office temp lockfile was never indexed
        assert all("~$ignored" not in f.filename for f in store.list_recent_files(limit=10))
        assert vs.count == 2
    finally:
        watcher.stop()
        assert watcher.is_running is False


def test_workspace_service_background_indexing_and_streamlit_apptest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = tmp_path / "workspace_docs"
    corpus.mkdir()
    (corpus / "rag.md").write_text("RAG architecture uses hybrid retrieval.", encoding="utf-8")
    (corpus / "dbms.md").write_text("DBMS uses SQLite WAL and B+ trees.", encoding="utf-8")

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
        retrieval=RetrievalConfig(embedding_model="test-watch-4d", embedding_dim=4),
    )

    local_cfg = tmp_path / "local_settings.yaml"
    service = WorkspaceService(cfg, local_config_path=local_cfg)
    # Inject fast deterministic fake embedder so test stays quick & offline.
    service.embedder = _WatcherFakeEmbedder()  # type: ignore[assignment]
    service.configure_workspace([str(corpus)], read_only=True, persist=True)
    assert local_cfg.exists()

    try:
        service.start_indexing(background=True)
        snap = service.wait_for_indexing(timeout=10.0)
        assert snap.status == "completed"
        assert snap.files_indexed == 2
        assert snap.total_vectors == 2

        hits = service.search("RAG architecture", mode="hybrid", limit=5)
        assert len(hits) >= 1
        assert hits[0].filename == "rag.md"

        prev = service.preview_document(hits[0].path)
        assert "hybrid retrieval" in prev.content

        chat_resp = service.chat("Find the document where I studied RAG architecture.")
        assert chat_resp.results[0].filename == "rag.md"

        # Smoke-test Streamlit AppTest against our service without mutating real data/
        import app.ui.streamlit_app as ui_mod

        monkeypatch.setattr(ui_mod, "get_workspace_service", lambda: service)
        at = AppTest.from_file(str(Path(ui_mod.__file__).resolve()))
        at.run(timeout=15)
        assert not at.exception
    finally:
        service.shutdown()
