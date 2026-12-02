"""Synchronizes SQLite chunks and tombstones incrementally with the local vector store."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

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
    2. Embed pending chunks -> checkpoint vector store every N batches and on finish -> mark embedded=1.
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

    def sync(
        self,
        *,
        batch_size: int = 64,
        save_every_batches: int = 16,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> VectorSyncReport:
        """Process all pending deletions and unembedded chunks with bounded checkpoints."""
        batch_limit = max(1, batch_size)
        checkpoint_interval = max(1, save_every_batches)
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
        batches_since_save = 0
        pending_mark_ids: list[int] = []
        last_chunk_id = 0
        try:
            while True:
                batch = self.store.fetch_unembedded_chunks(
                    limit=batch_limit,
                    after_id=last_chunk_id,
                )
                if not batch:
                    break
                chunk_ids = [cid for cid, _ in batch]
                last_chunk_id = chunk_ids[-1]
                texts = [text for _, text in batch]

                vectors = self.embedder.embed_documents(texts)
                self.vector_store.add_vectors(chunk_ids, vectors)
                added_total += len(chunk_ids)
                batches_since_save += 1

                # Always mark chunks embedded ONLY after vectors are persisted to disk.
                pending_mark_ids.extend(chunk_ids)
                if batches_since_save >= checkpoint_interval:
                    self.vector_store.save()
                    self.store.mark_chunks_embedded(pending_mark_ids)
                    pending_mark_ids.clear()
                    batches_since_save = 0

                if progress_callback is not None:
                    progress_callback(added_total, self.vector_store.count)
        finally:
            if pending_mark_ids:
                self.vector_store.save()
                self.store.mark_chunks_embedded(pending_mark_ids)

        return VectorSyncReport(
            vectors_removed=removed_total,
            vectors_added=added_total,
            total_vectors=self.vector_store.count,
        )
