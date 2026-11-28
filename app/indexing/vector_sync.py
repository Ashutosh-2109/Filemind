"""Synchronizes SQLite chunks and tombstones incrementally with the local vector store."""

from __future__ import annotations

from dataclasses import dataclass

from app.indexing.store import IndexStore
from app.retrieval.embeddings import TextEmbedder
from app.retrieval.vector_store import VectorStore


@dataclass(frozen=True)
class VectorSyncReport:
    """Summary of vectors removed and newly embedded during one sync pass."""

    vectors_removed: int
    vectors_added: int
    total_vectors: int


class VectorIndexSynchronizer:
    """Keeps the VectorStore consistent with SQLite chunks and vector_tombstones.

    Crash-consistency order:
    1. Apply deletions to vector store -> save atomically -> clear SQLite tombstones.
    2. Embed pending chunks -> add to vector store -> save atomically -> mark embedded=1.
    If interrupted mid-step, re-running is idempotent without missing vectors.
    """

    def __init__(
        self,
        store: IndexStore,
        vector_store: VectorStore,
        embedder: TextEmbedder,
    ) -> None:
        self.store = store
        self.vector_store = vector_store
        self.embedder = embedder

    def sync(self, *, batch_size: int = 64) -> VectorSyncReport:
        """Process all pending deletions and unembedded chunks in bounded batches."""
        batch_limit = max(1, batch_size)
        removed_total = 0
        added_total = 0

        # 1. Reconcile deleted or replaced chunk IDs first.
        while True:
            tombstones = self.store.fetch_pending_vector_tombstones(limit=500)
            if not tombstones:
                break
            removed = self.vector_store.remove_ids(tombstones)
            removed_total += removed
            if removed > 0:
                self.vector_store.save()
            self.store.clear_vector_tombstones(tombstones)

        # 2. Embed unembedded active chunks in VRAM/RAM-bounded batches.
        while True:
            batch = self.store.fetch_unembedded_chunks(limit=batch_limit)
            if not batch:
                break
            chunk_ids = [cid for cid, _ in batch]
            texts = [text for _, text in batch]

            vectors = self.embedder.embed_documents(texts)
            self.vector_store.add_vectors(chunk_ids, vectors)
            self.vector_store.save()
            self.store.mark_chunks_embedded(chunk_ids)
            added_total += len(chunk_ids)

        return VectorSyncReport(
            vectors_removed=removed_total,
            vectors_added=added_total,
            total_vectors=self.vector_store.count,
        )
