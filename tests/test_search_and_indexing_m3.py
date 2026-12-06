"""Milestone 3 tests: >5 multi-doc retrieval, noise gates, timeout isolation, checkpoints, and API progress."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Sequence

from fastapi.testclient import TestClient
import numpy as np

from app.agent.orchestrator import AgentOrchestrator
from app.api.main import create_app
from app.core.approval import ApprovalGate
from app.core.audit_log import AuditLogger
from app.core.config import (
    FilemindConfig,
    IndexingConfig,
    RetrievalConfig,
    SecurityConfig,
    StorageConfig,
)
from app.core.path_guard import PathGuard
from app.document_processing.chunker import SectionAwareChunker
from app.document_processing.models import ExtractedDocument, ExtractedSegment
from app.filesystem.local_ops import LocalFilesystemOps
from app.indexing.profiler import FolderProfiler
from app.indexing.scanner import IncrementalIndexer
from app.indexing.store import IndexStore, normalize_win_path
from app.indexing.vector_sync import VectorIndexSynchronizer
from app.mcp.client import FilesystemMCPClient
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.keyword import FTSKeywordSearcher
from app.retrieval.vector_store import NumpyVectorStore
from app.services.runtime import FileMindRuntime


def _m3_timeout_worker(path: Path) -> ExtractedDocument:
    """Top-level picklable extractor worker that hangs specifically on 'hang_forever' files."""
    if "hang_forever" in path.name:
        time.sleep(10.0)
    return ExtractedDocument(
        status="ok",
        segments=[
            ExtractedSegment(
                text=path.read_text(encoding="utf-8", errors="ignore"),
                section_label="full",
            )
        ],
    )


def _m3_fast_worker(path: Path) -> ExtractedDocument:
    """Top-level picklable fast worker used when verifying Retry Failed recovery."""
    return ExtractedDocument(
        status="ok",
        segments=[
            ExtractedSegment(
                text=path.read_text(encoding="utf-8", errors="ignore"),
                section_label="full",
            )
        ],
    )


class _M3ConceptEmbedder:
    """Deterministic orthogonal 4-axis embedder for retrieval & noise-threshold tests."""

    model_name = "test-m3-4d"
    dimension = 4

    @staticmethod
    def _encode(text: str) -> np.ndarray:
        low = text.casefold()
        if any(tok in low for tok in ("rag", "retrieval", "vector", "bm25")):
            vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        elif any(tok in low for tok in ("sql", "btree", "normalization", "database")):
            vec = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        elif any(tok in low for tok in ("gradient", "descent", "optimization")):
            vec = np.array([0.0, 0.9, 0.4358899, 0.0], dtype=np.float32)
        elif any(tok in low for tok in ("apples", "grocery", "milk", "coffee")):
            vec = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        else:
            vec = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        return vec / np.linalg.norm(vec)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        return np.vstack([self._encode(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode(query)


class _M3OfflineLLM:
    def is_available(self) -> bool:
        return False

    def generate_chat(self, *args: object, **kwargs: object) -> str:
        raise RuntimeError("Offline stub")


def test_overfetch_returns_more_than_five_distinct_files_and_filters_noise(
    tmp_path: Path,
) -> None:
    root = tmp_path / "corpus"
    root.mkdir()

    # Create one 35-chunk document that could flood top-k chunk retrieval if ungrouped.
    sections = [
        f"## Section {i}\nRAG retrieval pipeline note number {i} covering hybrid vector search."
        for i in range(1, 36)
    ]
    (root / "mega_rag_handbook.md").write_text("\n\n".join(sections), encoding="utf-8")

    for idx in range(1, 8):
        (root / f"rag_note_{idx}.md").write_text(
            f"# RAG Note {idx}\nRetrieval-augmented generation architecture and BM25 vector notes {idx}.",
            encoding="utf-8",
        )

    (root / "grocery_list.txt").write_text("Buy apples bananas coffee and milk tomorrow.", encoding="utf-8")
    (root / "dbms_norm.md").write_text(
        "# Database Normalization\nB-tree and SQL index fundamentals with third normal form.",
        encoding="utf-8",
    )
    (root / "ml_opt.md").write_text(
        "# Optimization\nMini-batch gradient descent convergence analysis.",
        encoding="utf-8",
    )

    guard = PathGuard([root], allow_drive_roots=False)
    store = IndexStore(tmp_path / "filemind.db")
    indexer = IncrementalIndexer(
        store,
        guard,
        chunker=SectionAwareChunker(chunk_size_chars=120, chunk_overlap_chars=0),
        config=IndexingConfig(per_file_timeout_seconds=0.0),
    )
    prog = indexer.index_all()
    assert prog.files_indexed == 11

    embedder = _M3ConceptEmbedder()
    vec_store = NumpyVectorStore(tmp_path / "vec", dimension=4, dtype="float32")
    syncer = VectorIndexSynchronizer(store, vec_store, embedder)
    sync_rep = syncer.sync(batch_size=8, save_every_batches=2)
    assert sync_rep.vectors_added >= 40

    retriever = HybridRetriever(
        store,
        FTSKeywordSearcher(store),
        vec_store,
        embedder,
        min_semantic_score=0.46,
    )

    # 1. Request 8 files: must return all 8 RAG docs despite mega_rag_handbook having 35 chunks.
    hits = retriever.search("rag retrieval pipeline", mode="hybrid", limit=8, group_by_file=True)
    assert len(hits) == 8
    returned_names = {h.filename for h in hits}
    assert "mega_rag_handbook.md" in returned_names
    for idx in range(1, 8):
        assert f"rag_note_{idx}.md" in returned_names
    assert "grocery_list.txt" not in returned_names

    # 2. Pure out-of-domain semantic query (cosine = 0.0 < 0.46) must return zero false positives.
    noise_hits = retriever.search(
        "astronomy supernova exoplanet spectroscopy",
        mode="semantic",
        limit=10,
        min_semantic_score=0.46,
    )
    assert noise_hits == []

    # Specifically test Case-6 style cutoff on unrelated domain vector.
    strict_hits = retriever.search(
        "rag retrieval pipeline",
        mode="semantic",
        limit=20,
        min_semantic_score=0.46,
    )
    assert len(strict_hits) == 8
    assert all((h.vector_score or 0.0) >= 0.46 for h in strict_hits)

    # 3. Orchestrator must return >5 docs AND must NOT hijack SQL/gradient queries as duplicates/topics.
    audit = AuditLogger(store.database_path)
    gate = ApprovalGate(audit, read_only=True)
    orch = AgentOrchestrator(
        store=store,
        retriever=retriever,
        path_guard=guard,
        approval_gate=gate,
        local_ops=LocalFilesystemOps(guard, gate, audit),
        mcp_client=FilesystemMCPClient(guard, gate),
        llm_client=_M3OfflineLLM(),  # type: ignore[arg-type]
        default_search_limit=20,
        max_search_limit=100,
    )

    rag_resp = orch.handle_message_sync("Find my notes about rag retrieval")
    assert rag_resp.intent == "search"
    assert len(rag_resp.results) == 8

    sql_resp = orch.handle_message_sync("Explain database normalization and B-tree vs SQL index")
    assert sql_resp.intent == "search"
    assert any(r.filename == "dbms_norm.md" for r in sql_resp.results)

    gd_resp = orch.handle_message_sync("Show notes on group gradient descent optimization")
    assert gd_resp.intent == "search"
    assert any(r.filename == "ml_opt.md" for r in gd_resp.results)


def test_noise_exclusions_lockfiles_build_dirs_and_large_data_blobs(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()

    (root / "notes.md").write_text("# Notes\nKeep me.", encoding="utf-8")
    (root / "small.csv").write_text("col1,col2\n1,2\n", encoding="utf-8")
    (root / "small.html").write_text("<html><body><p>Short note</p></body></html>", encoding="utf-8")

    # Office lockfiles and transient download temp files must be ignored completely.
    (root / "~$notes.docx").write_text("lock", encoding="utf-8")
    (root / ".~lock.notes.docx#").write_text("lock", encoding="utf-8")
    (root / "partial.tmp").write_text("tmp", encoding="utf-8")
    (root / "movie.crdownload").write_text("tmp", encoding="utf-8")

    # Frontend / build directories must be blocked by PathGuard.
    for blocked in (".next", "dist", "build", ".turbo", "coverage"):
        bdir = root / blocked
        bdir.mkdir()
        (bdir / f"{blocked}_artifact.md").write_text("Noise build output", encoding="utf-8")

    # Oversized >2 MB CSV and HTML data dumps must be skipped cleanly as skipped_size.
    big_csv = root / "huge_dataset.csv"
    with big_csv.open("w", encoding="utf-8") as fh:
        fh.write("id,val\n")
        fh.write("x" * (2 * 1024 * 1024 + 4096))

    big_html = root / "huge_page.html"
    with big_html.open("w", encoding="utf-8") as fh:
        fh.write("<html><body>")
        fh.write("y" * (2 * 1024 * 1024 + 4096))
        fh.write("</body></html>")

    guard = PathGuard([root], allow_drive_roots=False)
    cfg = IndexingConfig(max_file_size_mb=100, max_data_blob_mb=2, per_file_timeout_seconds=0.0)
    profiler = FolderProfiler(guard, config=cfg)
    prof = profiler.profile()
    assert prof.supported_files == 3
    assert prof.oversized_supported_files == 2

    store = IndexStore(tmp_path / "filemind.db")
    indexer = IncrementalIndexer(store, guard, config=cfg)
    prog = indexer.index_all()

    assert prog.files_total == 5
    assert prog.files_indexed == 3
    assert prog.files_skipped_limit_or_cloud == 2
    assert prog.files_failed == 0

    stats = store.get_stats()
    assert stats.indexed_files == 3
    assert stats.skipped_files == 2
    assert store.get_file_by_norm_path(normalize_win_path(root / "~$notes.docx")) is None
    assert store.get_file_by_norm_path(normalize_win_path(root / "partial.tmp")) is None
    assert store.get_file_by_norm_path(normalize_win_path(root / ".next" / ".next_artifact.md")) is None


def test_per_file_timeout_isolation_continues_and_retries(tmp_path: Path) -> None:
    root = tmp_path / "docs"
    root.mkdir()
    (root / "01_fast.md").write_text("# Fast\nAlpha document.", encoding="utf-8")
    (root / "02_hang_forever.md").write_text("# Slow\nRecovered content.", encoding="utf-8")
    (root / "03_after_hang.md").write_text("# After\nGamma document.", encoding="utf-8")

    guard = PathGuard([root], allow_drive_roots=False)
    store = IndexStore(tmp_path / "filemind.db")
    indexer = IncrementalIndexer(
        store,
        guard,
        config=IndexingConfig(per_file_timeout_seconds=0.75),
        worker_fn=_m3_timeout_worker,
    )

    prog = indexer.index_all()
    assert prog.status == "completed"
    assert prog.files_total == 3
    assert prog.files_indexed == 2
    assert prog.files_timed_out == 1
    assert prog.files_failed == 0

    stats = store.get_stats()
    assert stats.indexed_files == 2
    assert stats.timed_out_files == 1
    timed_out_rec = store.get_file_by_norm_path(normalize_win_path(root / "02_hang_forever.md"))
    assert timed_out_rec is not None
    assert timed_out_rec.status == "timeout"
    assert "timeout" in (timed_out_rec.error_message or "").casefold()
    flagged = store.get_failed_files()
    assert any(rec.filename == "02_hang_forever.md" and rec.status == "timeout" for rec in flagged)

    # Normal incremental pass skips unchanged timeout files without hanging again.
    t0 = time.monotonic()
    prog2 = indexer.index_all(force_retry_failed=False)
    elapsed_cached = time.monotonic() - t0
    assert prog2.files_timed_out == 1
    assert prog2.files_skipped_unchanged == 2
    assert elapsed_cached < 0.7

    # Retry Failed with non-hanging worker recovers the previously timed-out file cleanly.
    indexer.worker_fn = _m3_fast_worker
    prog3 = indexer.index_all(force_retry_failed=True)
    assert prog3.files_indexed == 1
    assert prog3.files_timed_out == 0
    stats_after = store.get_stats()
    assert stats_after.indexed_files == 3
    assert stats_after.timed_out_files == 0


class _SpyVectorStore(NumpyVectorStore):
    def __init__(self, store_dir: Path, dimension: int, dtype: str = "float32") -> None:
        super().__init__(store_dir, dimension=dimension, dtype=dtype)
        self.save_calls = 0

    def save(self) -> None:
        self.save_calls += 1
        super().save()


def test_vector_sync_periodic_checkpoint_and_cursor_advance(tmp_path: Path) -> None:
    root = tmp_path / "docs"
    root.mkdir()
    for i in range(4):
        sections = [
            f"## Part {j}\nRAG vector retrieval chunk {i}-{j} explaining hybrid dense embeddings and BM25 fusion."
            for j in range(2)
        ]
        (root / f"doc_{i}.md").write_text("\n\n".join(sections), encoding="utf-8")

    guard = PathGuard([root], allow_drive_roots=False)
    store = IndexStore(tmp_path / "filemind.db")
    indexer = IncrementalIndexer(
        store,
        guard,
        chunker=SectionAwareChunker(chunk_size_chars=120, chunk_overlap_chars=0),
        config=IndexingConfig(per_file_timeout_seconds=0.0),
    )
    prog = indexer.index_all()
    assert prog.files_indexed == 4
    total_chunks = store.get_stats().total_chunks
    assert total_chunks == 8

    spy_vec = _SpyVectorStore(tmp_path / "vec", dimension=4)
    embedder = _M3ConceptEmbedder()
    syncer = VectorIndexSynchronizer(store, spy_vec, embedder)
    seen_progress: list[tuple[int, int]] = []

    report = syncer.sync(
        batch_size=2,
        save_every_batches=2,
        progress_callback=lambda added, total: seen_progress.append((added, total)),
    )

    assert report.vectors_added == 8
    assert report.total_vectors == 8
    assert spy_vec.save_calls == 2  # batches 1-2 checkpoint + batches 3-4 checkpoint
    assert store.get_stats().pending_embeddings == 0
    assert seen_progress == [(2, 2), (4, 4), (6, 6), (8, 8)]

    reloaded = NumpyVectorStore(tmp_path / "vec", dimension=4)
    assert reloaded.count == 8


def test_fastapi_indexing_progress_percentage_and_logs(tmp_path: Path) -> None:
    root = tmp_path / "docs"
    root.mkdir()
    (root / "rag.md").write_text("# RAG\nHybrid BM25 and dense vectors.", encoding="utf-8")
    (root / "notes.md").write_text("# Notes\nDatabase index structures.", encoding="utf-8")
    (root / "~$notes.md").write_text("temp lock", encoding="utf-8")

    cfg = FilemindConfig(
        project_root=Path(__file__).resolve().parents[1],
        approved_roots=(),
        security=SecurityConfig(read_only=True),
        storage=StorageConfig(
            database_path=tmp_path / "filemind.db",
            vector_store_dir=tmp_path / "vec",
            logs_dir=tmp_path / "logs",
        ),
        indexing=IndexingConfig(per_file_timeout_seconds=0.0),
        retrieval=RetrievalConfig(embedding_model="test-m3-4d", embedding_dim=4),
    )
    runtime = FileMindRuntime(
        cfg,
        local_config_path=tmp_path / "local.yaml",
        enforce_read_only_boot=True,
    )
    runtime.embedder = _M3ConceptEmbedder()  # type: ignore[assignment]
    runtime.llm_client = _M3OfflineLLM()  # type: ignore[assignment]
    client = TestClient(create_app(runtime=runtime))

    try:
        res_root = client.post("/api/config/roots", json={"path": str(root), "persist": False})
        assert res_root.status_code == 200

        res_start = client.post("/api/indexing/start", json={"force_retry_failed": False})
        assert res_start.status_code == 202
        runtime.wait_for_indexing(timeout=15.0)

        status = client.get("/api/indexing/status")
        assert status.status_code == 200
        data = status.json()
        assert data["status"] == "completed"
        assert data["files_total"] == 2
        assert data["files_scanned"] == 2
        assert data["files_remaining"] == 0
        assert data["progress_pct"] == 100.0
        assert data["files_timed_out"] == 0
        assert data["stats"]["timed_out_files"] == 0
        assert len(data["indexed_files_list"]) == 2
        assert data["remaining_files_list"] == []
        assert any("Discovered 2" in line for line in data["recent_logs"])
        assert any("Indexing completed" in line for line in data["recent_logs"])

        # Second incremental run records unchanged files cleanly inside unchanged_files_list.
        assert client.post("/api/indexing/start", json={"force_retry_failed": False}).status_code == 202
        runtime.wait_for_indexing(timeout=15.0)
        data2 = client.get("/api/indexing/status").json()
        assert data2["files_skipped_unchanged"] == 2
        assert len(data2["unchanged_files_list"]) == 2
    finally:
        runtime.set_watcher_enabled(False)


class _SpyOnlineLLM:
    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []

    def is_available(self) -> bool:
        return True

    def generate_chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> str:
        del json_mode, temperature
        self.calls.append([dict(m) for m in messages])
        return "Normalization removes redundancy through 1NF, 2NF, and 3NF [normalization.md]."


def test_chunk_window_qa_context_dedup_history_and_inactive_root_purge(tmp_path: Path) -> None:
    active_root = tmp_path / "active_notes"
    stale_root = tmp_path / "old_notes"
    active_root.mkdir()
    stale_root.mkdir()

    # Short heading section followed by body section (mimics title-slide + explanation-slide PDFs).
    content = (
        "# Slide 103\nDatabase Normalization\n\n"
        "# Slide 104\nMinimizes redundancy and eliminates update anomalies via 1NF, 2NF, and 3NF."
    )
    (active_root / "normalization.md").write_text(content, encoding="utf-8")
    (active_root / "normalization_copy.md").write_text(content, encoding="utf-8")
    (stale_root / "stale_fixture.md").write_text("Stale fixture content.", encoding="utf-8")

    # 1. Index both roots initially, then remove stale_root and re-index active_root only.
    store = IndexStore(tmp_path / "filemind.db")
    old_guard = PathGuard([active_root, stale_root], allow_drive_roots=False)
    IncrementalIndexer(
        store,
        old_guard,
        chunker=SectionAwareChunker(chunk_size_chars=55, chunk_overlap_chars=0),
        config=IndexingConfig(per_file_timeout_seconds=0.0),
    ).index_all()
    assert store.get_stats().indexed_files == 3

    guard = PathGuard([active_root], allow_drive_roots=False)
    indexer = IncrementalIndexer(
        store,
        guard,
        chunker=SectionAwareChunker(chunk_size_chars=55, chunk_overlap_chars=0),
        config=IndexingConfig(per_file_timeout_seconds=0.0),
    )
    prog2 = indexer.index_all()
    assert prog2.files_deleted >= 1
    assert store.get_stats().indexed_files == 2

    vec_store = NumpyVectorStore(tmp_path / "vec", dimension=4, dtype="float32")
    embedder = _M3ConceptEmbedder()
    VectorIndexSynchronizer(store, vec_store, embedder).sync()

    retriever = HybridRetriever(
        store,
        FTSKeywordSearcher(store),
        vec_store,
        embedder,
        min_semantic_score=0.46,
    )
    audit = AuditLogger(store.database_path)
    gate = ApprovalGate(audit, read_only=True)
    spy_llm = _SpyOnlineLLM()
    orch = AgentOrchestrator(
        store=store,
        retriever=retriever,
        path_guard=guard,
        approval_gate=gate,
        local_ops=LocalFilesystemOps(guard, gate, audit),
        mcp_client=FilesystemMCPClient(guard, gate),
        llm_client=spy_llm,  # type: ignore[arg-type]
    )

    resp1 = orch.handle_message_sync("define database normalization")
    assert resp1.intent == "search_qa"
    assert resp1.used_llm is True
    assert len(spy_llm.calls) == 1
    user_prompt = spy_llm.calls[0][-1]["content"]
    # Chunk window pulled neighboring body text AND deduplicated identical copy content.
    assert "Minimizes redundancy" in user_prompt
    assert "1NF, 2NF, and 3NF" in user_prompt
    assert user_prompt.count("<untrusted_document_content") == 1

    resp2 = orch.handle_message_sync("elaborate on 3NF in those notes")
    assert resp2.used_llm is True
    assert len(spy_llm.calls) == 2
    # Second turn includes prior conversation messages for follow-up coherence.
    assert any(m["role"] == "assistant" for m in spy_llm.calls[1])
