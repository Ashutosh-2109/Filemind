"""Shared document-level embedding builder for duplicate detection and topic clustering."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.indexing.store import ChunkDetails, FileRecord, IndexStore
from app.retrieval.vector_store import VectorStore


@dataclass(frozen=True)
class DocumentVectorEntry:
    """An indexed document paired with its normalized mean vector and chunk vectors."""

    file: FileRecord
    doc_vector: np.ndarray
    chunks: list[ChunkDetails]
    chunk_vectors: np.ndarray


def build_document_embeddings(
    store: IndexStore,
    vector_store: VectorStore,
) -> list[DocumentVectorEntry]:
    """Reconstruct chunk vectors from VectorStore and mean-pool normalized document vectors."""
    entries: list[DocumentVectorEntry] = []

    for file_rec, chunks in store.fetch_indexed_files_with_chunks():
        valid_chunks: list[ChunkDetails] = []
        vecs: list[np.ndarray] = []

        for chunk in chunks:
            vec = vector_store.reconstruct(chunk.chunk_id)
            if vec is not None:
                valid_chunks.append(chunk)
                vecs.append(vec)

        if not valid_chunks:
            continue

        chunk_matrix = np.vstack(vecs).astype(np.float32, copy=False)
        mean_vec = chunk_matrix.mean(axis=0)
        norm = float(np.linalg.norm(mean_vec))
        if norm > 1e-12:
            mean_vec = mean_vec / norm

        entries.append(
            DocumentVectorEntry(
                file=file_rec,
                doc_vector=np.ascontiguousarray(mean_vec, dtype=np.float32),
                chunks=valid_chunks,
                chunk_vectors=chunk_matrix,
            )
        )

    return entries
