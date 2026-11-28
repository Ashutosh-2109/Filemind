"""Tests for IncrementalIndexer: unchanged skip, edits, mtime-only touch, moves, deletes, pause/resume."""

from __future__ import annotations

import os
import shutil
import threading
from pathlib import Path

import pymupdf

from app.core.config import IndexingConfig
from app.core.path_guard import PathGuard
from app.indexing.scanner import IncrementalIndexer
from app.indexing.store import IndexStore
from app.retrieval.keyword import FTSKeywordSearcher


def _make_pdf(path: Path, body: str) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), body)
    doc.save(path)
    doc.close()


def test_incremental_index_lifecycle_and_reconciliation(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "rag.md").write_text("# RAG\nRetrieval-Augmented Generation notes.", encoding="utf-8")
    (corpus / "ml.txt").write_text("Gradient descent optimization methods.", encoding="utf-8")
    _make_pdf(corpus / "dbms.pdf", "DBMS uses B+ trees and WAL logs.")

    # Ignored directory inside root (.git) and oversized file should not be indexed.
    git_dir = corpus / ".git"
    git_dir.mkdir()
    (git_dir / "config").write_text("ignored secret", encoding="utf-8")
    (corpus / "huge.txt").write_bytes(b"a" * (2 * 1024 * 1024))

    # Corrupt PDF to test per-file failure isolation and retry capping.
    (corpus / "broken.pdf").write_bytes(b"not a valid pdf")

    store = IndexStore(tmp_path / "filemind.db")
    guard = PathGuard([corpus])
    indexer = IncrementalIndexer(
        store,
        guard,
        config=IndexingConfig(max_file_size_mb=1, chunk_size_chars=500, chunk_overlap_chars=50),
        checkpoint_batch_size=2,
        max_retries=2,
    )

    # 1. Initial index pass
    first = indexer.index_all()
    assert first.status == "completed"
    assert first.files_indexed == 3
    assert first.files_failed == 1
    assert first.files_skipped_limit_or_cloud == 1

    # Simulate M3 having embedded chunks of rag.md so edits/deletes test vector_tombstones.
    with store.connect() as conn:
        conn.execute("UPDATE chunks SET embedded = 1;")

    # 2. Second pass with no changes -> skips unchanged files cleanly
    second = indexer.index_all()
    assert second.files_indexed == 0
    assert second.files_skipped_unchanged == 3

    # 3. Touch mtime without changing content -> SHA-256 matches, no re-indexing
    ml_file = corpus / "ml.txt"
    st = ml_file.stat()
    os.utime(ml_file, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    third = indexer.index_all()
    assert third.files_indexed == 0
    assert third.files_skipped_unchanged == 3

    # 4. Edit rag.md -> re-indexes rag.md & adds old chunk ID to vector_tombstones
    (corpus / "rag.md").write_text(
        "# RAG Updated\nVector databases store dense embeddings.", encoding="utf-8"
    )
    # Move ml.txt -> ml_renamed.txt -> detected as move via SHA-256 without re-extracting
    moved_ml = corpus / "sub" / "ml_renamed.txt"
    moved_ml.parent.mkdir()
    shutil.move(str(ml_file), str(moved_ml))
    # Delete dbms.pdf -> reconciled cleanly
    (corpus / "dbms.pdf").unlink()

    fourth = indexer.index_all()
    assert fourth.files_indexed == 1
    assert fourth.files_moved == 1
    assert fourth.files_deleted == 1

    stats = store.get_stats()
    assert stats.indexed_files == 2  # rag.md + ml_renamed.txt
    assert stats.deleted_files == 1
    assert stats.pending_vector_deletes >= 2  # old rag.md + deleted dbms.pdf

    # FTS5 reflects updated content, new moved filename, and excludes deleted file
    searcher = FTSKeywordSearcher(store)
    assert len(searcher.search("Vector databases")) == 1
    moved_hits = searcher.search("ml_renamed")
    assert len(moved_hits) == 1
    assert moved_hits[0].path.endswith("ml_renamed.txt")
    assert searcher.search("B+ trees") == []


def test_pause_and_resume_skips_completed_files_and_preserves_index(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for i in range(4):
        (corpus / f"doc_{i}.txt").write_text(f"Document number {i} content.", encoding="utf-8")

    store = IndexStore(tmp_path / "filemind.db")
    guard = PathGuard([corpus])
    indexer = IncrementalIndexer(store, guard, checkpoint_batch_size=1)

    pause_event = threading.Event()

    def pause_after_two(progress) -> None:
        if progress.files_indexed >= 2:
            pause_event.set()

    paused = indexer.index_all(pause_event=pause_event, progress_callback=pause_after_two)
    assert paused.status == "paused"
    assert paused.files_indexed == 2

    resumed = indexer.index_all()
    assert resumed.status == "completed"
    assert resumed.files_skipped_unchanged == 2
    assert resumed.files_indexed == 2
    assert store.get_stats().indexed_files == 4
