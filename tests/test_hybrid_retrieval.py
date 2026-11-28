"""Tests for NumpyVectorStore, VectorIndexSynchronizer, HybridRetriever, and BGE CUDA."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np
import pymupdf
import pytest

from app.core.path_guard import PathGuard
from app.indexing.scanner import IncrementalIndexer
from app.indexing.store import IndexStore
from app.indexing.vector_sync import VectorIndexSynchronizer
from app.retrieval.embeddings import SentenceTransformerEmbedder
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.keyword import FTSKeywordSearcher
from app.retrieval.vector_store import NumpyVectorStore, VectorStoreMismatchError


class _SemanticConceptFakeEmbedder:
    """Deterministic 4-dim test embedder encoding conceptual topic axes."""

    model_name = "test-fake-4d"
    dimension = 4

    @staticmethod
    def _encode_one(text: str) -> np.ndarray:
        lower = text.casefold()
        # Axis 0: dense representations / embeddings / vector similarity
        # Axis 1: RAG / retrieval / generation
        # Axis 2: DBMS / relational / SQL
        # Axis 3: ML optimization / gradient
        vec = np.array(
            [
                float(
                    any(
                        w in lower
                        for w in ("embedding", "embeddings", "neural vector", "latent space", "cosine")
                    )
                ),
                float(any(w in lower for w in ("rag", "retrieval-augmented", "hybrid search"))),
                float(any(w in lower for w in ("dbms", "relational", "b+ tree", "sql"))),
                float(any(w in lower for w in ("gradient", "sgd", "optimization"))),
            ],
            dtype=np.float32,
        )
        if np.linalg.norm(vec) == 0.0:
            vec[0] = 0.1
        return vec / np.linalg.norm(vec)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query)


class _FakeReranker:
    """Boosts passages containing 'rerank_boost' for deterministic reranker verification."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        return [10.0 if "rerank_boost" in p.casefold() else 0.1 for p in passages]


def test_numpy_vector_store_crud_block_search_and_reload(tmp_path: Path) -> None:
    store_dir = tmp_path / "vec"
    vs = NumpyVectorStore(store_dir, dimension=4, model_name="test-fake-4d", dtype="float32")

    vecs = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    vs.add_vectors([10, 20, 30, 40], vecs)
    assert vs.count == 4

    # Idempotent overwrite of existing ID 20
    vs.add_vectors([20], np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
    assert vs.count == 4
    reconstructed = vs.reconstruct(20)
    assert reconstructed is not None
    assert np.allclose(reconstructed, [0.0, 0.0, 0.0, 1.0], atol=1e-5)

    # Multi-block search path matches expected cosine order
    hits = vs.search(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=2, block_rows=2)
    assert [cid for cid, _ in hits] == [10, 30]
    assert hits[0][1] == pytest.approx(1.0, abs=1e-5)

    vs.save()
    reloaded = NumpyVectorStore(store_dir, dimension=4, model_name="test-fake-4d")
    assert reloaded.count == 4
    assert reloaded.remove_ids([10, 999]) == 1
    assert reloaded.count == 3
    assert reloaded.reconstruct(10) is None

    with pytest.raises(VectorStoreMismatchError):
        NumpyVectorStore(store_dir, dimension=384, model_name="BAAI/bge-small-en-v1.5")


def test_vector_sync_and_hybrid_rrf_retrieval_lifecycle(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()

    # Deliberately omits the word 'embeddings' from both filename and body!
    sem_doc = corpus / "latent_space.txt"
    sem_doc.write_text(
        "Neural vector encoders project passages into a latent space using cosine similarity.",
        encoding="utf-8",
    )
    old_ns = 1_600_000_000_000_000_000
    os.utime(sem_doc, ns=(old_ns, old_ns))

    (corpus / "rag_notes.md").write_text(
        "# RAG Architecture\nHybrid search combines BM25 and dense vectors. rerank_boost marker.",
        encoding="utf-8",
    )

    pdf_path = corpus / "dbms_guide.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "DBMS relational indexing uses B+ trees for range lookup.")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "DBMS query planners optimize SQL joins and vector embeddings.")
    doc.save(pdf_path)
    doc.close()

    store = IndexStore(tmp_path / "filemind.db")
    embedder = _SemanticConceptFakeEmbedder()
    vs = NumpyVectorStore(tmp_path / "vec", dimension=4, model_name=embedder.model_name)
    indexer = IncrementalIndexer(store, PathGuard([corpus]))
    syncer = VectorIndexSynchronizer(store, vs, embedder)

    indexer.index_all()
    report1 = syncer.sync(batch_size=2)
    assert report1.vectors_added == 4  # 2 text files + 2 PDF pages
    assert store.get_stats().pending_embeddings == 0

    # Re-syncing without changes does zero work
    report2 = syncer.sync()
    assert report2.vectors_added == 0
    assert report2.vectors_removed == 0

    retriever = HybridRetriever(
        store,
        FTSKeywordSearcher(store),
        vs,
        embedder,
        reranker=_FakeReranker(),
    )

    # 1. Semantic-only finds latent_space.txt for query 'embeddings' even without keyword match!
    sem_hits = retriever.search("embeddings", mode="semantic", limit=5)
    assert any(h.filename == "latent_space.txt" for h in sem_hits)

    # 2. Hybrid search combines keyword + vector signals cleanly
    hybrid_hits = retriever.search("DBMS vector embeddings", mode="hybrid", limit=5)
    assert hybrid_hits[0].filename == "dbms_guide.pdf"
    assert "Page 2" in hybrid_hits[0].matched_sections

    # 3. Document-scoped section search (group_by_file=False) locates exact PDF page
    dbms_file_id = hybrid_hits[0].file_id
    page_hits = retriever.search(
        "SQL joins",
        mode="hybrid",
        file_id=dbms_file_id,
        group_by_file=False,
        limit=5,
    )
    assert page_hits[0].page_or_section == "Page 2"

    # 4. Extension & recency filtering
    pdf_only = retriever.search("embeddings", mode="hybrid", extensions=[".pdf"], limit=5)
    assert all(h.ext == ".pdf" for h in pdf_only)

    recent_only = retriever.search(
        "cosine similarity",
        mode="semantic",
        modified_after_ns=1_700_000_000_000_000_000,
    )
    assert all(h.filename != "latent_space.txt" for h in recent_only)

    # 5. Cross-encoder reranker reorders candidates
    reranked = retriever.search("hybrid search", mode="hybrid", use_reranker=True, limit=3)
    assert reranked[0].filename == "rag_notes.md"
    assert reranked[0].rerank_score == pytest.approx(10.0)

    # 6. Deleting a file removes its vectors via tombstones on next sync
    sem_doc.unlink()
    indexer.index_all()
    report3 = syncer.sync()
    assert report3.vectors_removed == 1
    assert report3.total_vectors == 3
    assert store.get_stats().pending_vector_deletes == 0


def test_real_bge_embedder_on_cuda_sample_corpus(tmp_path: Path) -> None:
    """Verify real BAAI/bge-small-en-v1.5 retrieval on the sample_corpus fixture."""
    sample_corpus = (Path(__file__).resolve().parent / "fixtures" / "sample_corpus").resolve()
    store = IndexStore(tmp_path / "filemind.db")
    embedder = SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5", dimension=384, device="auto")
    vs = NumpyVectorStore(tmp_path / "vec", dimension=384, model_name=embedder.model_name)

    indexer = IncrementalIndexer(store, PathGuard([sample_corpus]))
    indexer.index_all()
    report = VectorIndexSynchronizer(store, vs, embedder).sync(batch_size=16)
    assert report.vectors_added >= 4
    assert embedder.device == "cuda"

    retriever = HybridRetriever(store, FTSKeywordSearcher(store), vs, embedder)
    # Query 'embeddings' has NO exact keyword match in semantic_representations.txt!
    results = retriever.search("embeddings", mode="hybrid", limit=4)
    assert len(results) >= 2
    top_names = [r.filename for r in results[:2]]
    assert "semantic_representations.txt" in top_names
