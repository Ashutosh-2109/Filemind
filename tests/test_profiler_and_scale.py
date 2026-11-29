"""Tests for Milestone 7: FolderProfiler dry-run, scale config, and float16 vector search."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from app.core.config import FilemindConfig, IndexingConfig, RetrievalConfig, SecurityConfig, StorageConfig, load_config
from app.core.path_guard import PathGuard
from app.indexing.profiler import FolderProfiler, format_profile_report
from app.retrieval.vector_store import NumpyVectorStore
from app.ui.service import WorkspaceService


def test_folder_profiler_counts_supported_unsupported_oversized_and_blocked(
    tmp_path: Path,
) -> None:
    root = tmp_path / "archive_sample"
    (root / "notes").mkdir(parents=True)
    (root / "media").mkdir(parents=True)
    (root / ".git").mkdir(parents=True)

    (root / "notes" / "rag.md").write_text("# RAG notes\n" * 40, encoding="utf-8")
    (root / "notes" / "code.py").write_text("print('hello filemind')\n", encoding="utf-8")
    # Oversized supported file (>1 MB cap used in test)
    (root / "notes" / "huge.txt").write_bytes(b"x" * (2 * 1024 * 1024))
    # Unsupported media/archive binaries
    (root / "media" / "lecture.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42" * 50)
    (root / "media" / "backup.zip").write_bytes(b"PK\x03\x04" * 20)
    # Blocked .git internals must not be included
    (root / ".git" / "config").write_text("[core]", encoding="utf-8")

    guard = PathGuard([root])
    profiler = FolderProfiler(guard, config=IndexingConfig(max_file_size_mb=1))
    report = profiler.profile(embedding_dim=384)

    assert report.total_dirs_blocked >= 1
    assert report.supported_files == 2
    assert report.oversized_supported_files == 1
    assert report.unsupported_files == 2
    assert report.estimated_chunks_conservative >= 2

    text_summary = format_profile_report(report)
    assert "Indexable supported: 2" in text_summary
    assert "Skipped unsupported: 2" in text_summary
    assert "Skipped oversized:   1" in text_summary


def test_scale_config_defaults_and_float16_25k_vector_search(tmp_path: Path) -> None:
    cfg = load_config()
    assert cfg.retrieval.vector_dtype == "float32"
    assert cfg.indexing.embed_batch_size == 32
    assert cfg.indexing.sync_batch_size == 64
    assert cfg.indexing.checkpoint_batch_size == 20

    # Benchmark 25,000 x 384 float16 vectors across blocked search (chunked memory bound)
    rng = np.random.default_rng(42)
    vecs = rng.normal(size=(25_000, 384)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    ids = list(range(1, 25_001))

    f16_dir = tmp_path / "vec_f16"
    vs16 = NumpyVectorStore(f16_dir, dimension=384, model_name="BAAI/bge-small-en-v1.5", dtype="float16")
    vs16.add_vectors(ids, vecs)
    vs16.save()

    # Exact float16 size check: 25,000 * 384 * 2 bytes ~ 19.2 MB (+ ~128-byte header)
    vec_bytes = (f16_dir / "vectors.npy").stat().st_size
    assert vec_bytes < 20_000_000

    # Verify top-1 exact recovery and sub-second search latency
    target_idx = 13_337
    query = vecs[target_idx - 1]
    t0 = time.perf_counter()
    hits = vs16.search(query, top_k=5, block_rows=10_000)
    elapsed = time.perf_counter() - t0

    assert hits[0][0] == target_idx
    assert hits[0][1] == pytest.approx(1.0, abs=5e-3)
    assert elapsed < 1.0


def test_workspace_service_exposes_dry_run_profiler(tmp_path: Path) -> None:
    corpus = tmp_path / "docs"
    corpus.mkdir()
    (corpus / "notes.md").write_text("# DBMS\nB+ tree notes.", encoding="utf-8")

    cfg = FilemindConfig(
        project_root=Path(__file__).resolve().parents[1],
        approved_roots=(str(corpus),),
        security=SecurityConfig(read_only=True),
        storage=StorageConfig(
            database_path=tmp_path / "filemind.db",
            vector_store_dir=tmp_path / "vec",
            logs_dir=tmp_path / "logs",
        ),
        indexing=IndexingConfig(),
        retrieval=RetrievalConfig(vector_dtype="float16"),
    )
    svc = WorkspaceService(cfg, local_config_path=tmp_path / "local.yaml")
    try:
        assert svc.vector_store._dtype_name == "float16"
        report = svc.profile_workspace()
        assert report.supported_files == 1
        # Dry-run profiler must NOT index any files into SQLite!
        assert svc.get_stats().total_files == 0
    finally:
        svc.shutdown()
