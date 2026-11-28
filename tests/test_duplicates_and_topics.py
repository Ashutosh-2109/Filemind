"""Tests for Milestone 5: SHA-256 duplicates, semantic similarity, clustering, and gated organization."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pytest

from app.agent.orchestrator import AgentOrchestrator
from app.core.approval import ApprovalDecision, ApprovalDeniedError, ApprovalGate
from app.core.audit_log import AuditLogger
from app.core.config import MCPConfig
from app.core.path_guard import PathGuard
from app.duplicate_detection.detector import find_exact_duplicates, find_similar_documents
from app.filesystem.local_ops import LocalFilesystemOps
from app.indexing.scanner import IncrementalIndexer
from app.indexing.store import IndexStore
from app.indexing.vector_sync import VectorIndexSynchronizer
from app.mcp.client import FilesystemMCPClient
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.keyword import FTSKeywordSearcher
from app.retrieval.vector_store import NumpyVectorStore
from app.topic_organization.organizer import TopicOrganizer, sanitize_folder_name


class _ClusterFakeEmbedder:
    """Produces clean orthogonal unit vectors across ML, DBMS, and OS topics."""

    model_name = "test-cluster-3d"
    dimension = 3

    @staticmethod
    def _encode(text: str) -> np.ndarray:
        low = text.casefold()
        ml = float(sum(w in low for w in ("neural", "gradient", "backpropagation", "pytorch", "loss")))
        dbms = float(sum(w in low for w in ("sql", "b+ tree", "acid", "transaction", "relational")))
        os_t = float(sum(w in low for w in ("kernel", "scheduler", "virtual memory", "paging", "mutex")))
        v = np.array([ml, dbms, os_t], dtype=np.float32)
        if np.linalg.norm(v) == 0.0:
            v[0] = 1.0
        return v / np.linalg.norm(v)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return np.vstack([self._encode(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode(query)


class _TopicNamingFakeLLM:
    def is_available(self) -> bool:
        return True

    def generate_chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> str:
        prompt = messages[-1]["content"].casefold()
        if "neural" in prompt or "gradient" in prompt:
            return "Machine Learning"
        if "sql" in prompt or "relational" in prompt:
            return "DBMS Systems"
        if "kernel" in prompt or "paging" in prompt:
            return "Operating Systems"
        return "General Notes"


def _build_m5_corpus(base: Path) -> Path:
    corpus = base / "corpus"
    (corpus / "inbox").mkdir(parents=True)
    (corpus / "archive").mkdir(parents=True)

    # Exact duplicate pair with different filenames
    shared_body = (
        "Relational database management systems guarantee ACID transactions with WAL logs "
        "and balanced B+ tree storage structures."
    )
    (corpus / "inbox" / "dbms_lecture1.txt").write_text(shared_body, encoding="utf-8")
    (corpus / "archive" / "renamed_copy_notes.txt").write_text(shared_body, encoding="utf-8")

    # Near-duplicate / semantically similar DBMS draft (different SHA-256!)
    (corpus / "inbox" / "dbms_revision.txt").write_text(
        "Relational SQL database engines enforce ACID transactions using write-ahead logging and B+ tree indexes.",
        encoding="utf-8",
    )

    # Machine Learning cluster (3 docs)
    (corpus / "inbox" / "ml_backprop.txt").write_text(
        "Neural networks optimize loss functions via gradient descent and backpropagation.",
        encoding="utf-8",
    )
    (corpus / "inbox" / "ml_optimizers.txt").write_text(
        "PyTorch neural training uses stochastic gradient descent and loss scheduling.",
        encoding="utf-8",
    )
    (corpus / "inbox" / "ml_deep.txt").write_text(
        "Deep neural models minimize cross-entropy loss with gradient clipping.",
        encoding="utf-8",
    )

    # Operating Systems cluster (3 docs)
    (corpus / "inbox" / "os_memory.txt").write_text(
        "Operating system virtual memory relies on page tables and paging translation.",
        encoding="utf-8",
    )
    (corpus / "inbox" / "os_sched.txt").write_text(
        "The OS kernel scheduler allocates CPU slices while mutex locks guard critical sections.",
        encoding="utf-8",
    )
    (corpus / "inbox" / "os_kernel.txt").write_text(
        "Kernel thread scheduling and virtual memory paging prevent process starvation.",
        encoding="utf-8",
    )
    return corpus


def test_exact_duplicates_and_semantic_near_duplicates(tmp_path: Path) -> None:
    corpus = _build_m5_corpus(tmp_path)
    db_path = tmp_path / "filemind.db"
    guard = PathGuard([corpus])
    store = IndexStore(db_path)
    embedder = _ClusterFakeEmbedder()
    vs = NumpyVectorStore(tmp_path / "vec", dimension=3, model_name=embedder.model_name)

    IncrementalIndexer(store, guard).index_all()
    VectorIndexSynchronizer(store, vs, embedder).sync()

    # Exact duplicates: dbms_lecture1.txt & renamed_copy_notes.txt
    exact = find_exact_duplicates(store)
    assert len(exact.groups) == 1
    assert exact.total_duplicate_files == 1
    assert exact.total_reclaimable_bytes == len((corpus / "inbox" / "dbms_lecture1.txt").read_bytes())
    dup_names = sorted(f.filename for f in exact.groups[0].files)
    assert dup_names == ["dbms_lecture1.txt", "renamed_copy_notes.txt"]
    # Safety invariant: nothing deleted
    assert all(Path(f.path).exists() for f in exact.groups[0].files)

    # Near-duplicates: dbms_revision.txt matches dbms_lecture1.txt / renamed_copy_notes.txt
    similar = find_similar_documents(store, vs, doc_threshold=0.90, chunk_threshold=0.90)
    assert len(similar) >= 1
    pair_names = {(p.file_a.filename, p.file_b.filename) for p in similar}
    assert any("dbms_revision.txt" in pair for pair in pair_names)
    top_pair = similar[0]
    assert top_pair.doc_similarity >= 0.90
    assert len(top_pair.overlapping_sections) >= 1
    assert "acid" in top_pair.common_topics or "relational" in top_pair.common_topics


def test_sanitize_folder_name_and_virtual_topic_clustering(tmp_path: Path) -> None:
    assert sanitize_folder_name('ML: Deep / "Learning"?') == "ML Deep Learning"
    assert sanitize_folder_name("CON") == "Topic_Collection"

    corpus = _build_m5_corpus(tmp_path)
    db_path = tmp_path / "filemind.db"
    guard = PathGuard([corpus])
    store = IndexStore(db_path)
    embedder = _ClusterFakeEmbedder()
    vs = NumpyVectorStore(tmp_path / "vec", dimension=3, model_name=embedder.model_name)

    IncrementalIndexer(store, guard).index_all()
    VectorIndexSynchronizer(store, vs, embedder).sync()

    organizer = TopicOrganizer(store, vs, guard, llm_client=_TopicNamingFakeLLM())
    report = organizer.organize_virtually(method="hdbscan", min_cluster_size=2, use_llm_naming=True)

    assert report.method_used == "hdbscan"
    assert report.used_llm_naming is True
    names = {c.topic.name for c in report.collections}
    assert {"Machine Learning", "DBMS Systems", "Operating Systems"} <= names
    # Virtual organization MUST NOT move any files on disk
    assert (corpus / "inbox" / "ml_backprop.txt").exists()
    assert len(store.list_virtual_topics()) == 3


@pytest.mark.asyncio
async def test_physical_topic_plan_requires_approval_and_updates_index_via_mcp(
    tmp_path: Path,
) -> None:
    corpus = _build_m5_corpus(tmp_path)
    db_path = tmp_path / "filemind.db"
    guard = PathGuard([corpus])
    store = IndexStore(db_path)
    embedder = _ClusterFakeEmbedder()
    vs = NumpyVectorStore(tmp_path / "vec", dimension=3, model_name=embedder.model_name)

    IncrementalIndexer(store, guard).index_all()
    VectorIndexSynchronizer(store, vs, embedder).sync()

    organizer = TopicOrganizer(store, vs, guard, llm_client=_TopicNamingFakeLLM())
    organizer.organize_virtually(method="kmeans", n_clusters=3, use_llm_naming=True)

    target_root = corpus / "organized"
    plan = organizer.plan_physical_organization(target_root)
    assert len(plan.planned_moves) == 9
    assert not target_root.exists()

    logger = AuditLogger(db_path)

    # 1. Read-only mode refuses execution
    ro_gate = ApprovalGate(logger, read_only=True)
    ro_mcp = FilesystemMCPClient(guard, ro_gate, MCPConfig())
    ro_res = await organizer.execute_organization_plan(plan, ro_mcp)
    assert ro_res.directories_created == 0
    assert ro_res.files_moved == 0
    assert len(ro_res.failures) >= 1
    assert not target_root.exists()

    # 2. User approval allows execution via live MCP STDIO and reconciles SQLite + FTS5
    rw_gate = ApprovalGate(
        logger,
        read_only=False,
        approver=lambda _act: ApprovalDecision(approved=True),
    )
    rw_mcp = FilesystemMCPClient(guard, rw_gate, MCPConfig())
    rw_res = await organizer.execute_organization_plan(plan, rw_mcp)
    assert rw_res.failures == []
    assert rw_res.directories_created == 4  # organized + 3 topic folders
    assert rw_res.files_moved == 9
    assert (target_root / "Machine Learning" / "ml_backprop.txt").is_file()
    assert not (corpus / "inbox" / "ml_backprop.txt").exists()

    # Hybrid search immediately resolves moved paths without re-embedding!
    retriever = HybridRetriever(store, FTSKeywordSearcher(store), vs, embedder)
    hits = retriever.search("backpropagation", mode="hybrid", limit=3)
    assert hits[0].path.endswith(str(Path("Machine Learning") / "ml_backprop.txt"))


@pytest.mark.asyncio
async def test_orchestrator_handles_duplicate_and_topic_queries(tmp_path: Path) -> None:
    corpus = _build_m5_corpus(tmp_path)
    db_path = tmp_path / "filemind.db"
    guard = PathGuard([corpus])
    store = IndexStore(db_path)
    embedder = _ClusterFakeEmbedder()
    vs = NumpyVectorStore(tmp_path / "vec", dimension=3, model_name=embedder.model_name)

    IncrementalIndexer(store, guard).index_all()
    VectorIndexSynchronizer(store, vs, embedder).sync()

    audit_logger = AuditLogger(db_path)
    gate = ApprovalGate(audit_logger, read_only=False)
    local_ops = LocalFilesystemOps(guard, gate, audit_logger)
    mcp_client = FilesystemMCPClient(guard, gate, MCPConfig())
    retriever = HybridRetriever(store, FTSKeywordSearcher(store), vs, embedder)

    orch = AgentOrchestrator(
        store=store,
        retriever=retriever,
        path_guard=guard,
        approval_gate=gate,
        local_ops=local_ops,
        mcp_client=mcp_client,
        llm_client=_TopicNamingFakeLLM(),
    )

    dup_resp = await orch.handle_message("Find duplicate and similar documents.")
    assert dup_resp.intent == "duplicates_and_similar"
    assert "Exact Duplicates" in dup_resp.reply
    assert "Semantically Similar Documents" in dup_resp.reply

    topic_resp = await orch.handle_message("Organize my documents according to their topics.")
    assert topic_resp.intent == "topic_organization_virtual"
    assert "no files were moved on disk" in topic_resp.reply
    assert (corpus / "inbox" / "ml_backprop.txt").exists()

    # Request physical move -> requires explicit confirm
    prop_resp = await orch.handle_message(f"Physically organize my documents into {corpus / 'sorted'}")
    assert prop_resp.intent == "organization_approval_required"
    assert not (corpus / "sorted").exists()

    exec_resp = await orch.handle_message("confirm")
    assert exec_resp.intent == "organization_executed"
    assert (corpus / "sorted" / "Machine Learning" / "ml_backprop.txt").is_file()
