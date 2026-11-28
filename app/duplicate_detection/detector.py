"""Exact duplicate (SHA-256) and semantic near-duplicate document detection.

Safety invariant: Duplicate detection NEVER deletes files automatically.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from app.indexing.store import FileRecord, IndexStore
from app.retrieval.doc_vectors import DocumentVectorEntry, build_document_embeddings
from app.retrieval.vector_store import VectorStore

_STOPWORDS: frozenset[str] = frozenset(
    {
        "about",
        "after",
        "also",
        "among",
        "between",
        "could",
        "every",
        "first",
        "from",
        "have",
        "into",
        "more",
        "most",
        "other",
        "some",
        "such",
        "than",
        "that",
        "their",
        "there",
        "these",
        "this",
        "those",
        "through",
        "using",
        "where",
        "which",
        "while",
        "with",
        "would",
    }
)


@dataclass(frozen=True)
class ExactDuplicateGroup:
    """Group of byte-identical files sharing the same SHA-256 digest."""

    sha256: str
    file_size_bytes: int
    reclaimable_bytes: int
    files: list[FileRecord]


@dataclass(frozen=True)
class ExactDuplicateReport:
    """Summary of all exact SHA-256 duplicate groups found in the index."""

    groups: list[ExactDuplicateGroup]
    total_duplicate_files: int
    total_reclaimable_bytes: int


@dataclass(frozen=True)
class OverlappingSection:
    """Pair of semantically aligned chunks/sections between two similar documents."""

    section_a: str | None
    snippet_a: str
    section_b: str | None
    snippet_b: str
    similarity: float


@dataclass(frozen=True)
class SimilarDocumentPair:
    """Pair of distinct documents with high semantic similarity and overlapping chunks."""

    file_a: FileRecord
    file_b: FileRecord
    doc_similarity: float
    common_topics: tuple[str, ...]
    overlapping_sections: list[OverlappingSection]


def _extract_shared_keywords(
    entry_a: DocumentVectorEntry,
    entry_b: DocumentVectorEntry,
    *,
    max_terms: int = 6,
) -> tuple[str, ...]:
    """Identify prominent shared terms across two similar documents."""
    counts_a: dict[str, int] = {}
    counts_b: dict[str, int] = {}

    for chunk in entry_a.chunks:
        for tok in re.findall(r"[a-z]{4,}", chunk.text.casefold()):
            if tok not in _STOPWORDS:
                counts_a[tok] = counts_a.get(tok, 0) + 1

    for chunk in entry_b.chunks:
        for tok in re.findall(r"[a-z]{4,}", chunk.text.casefold()):
            if tok not in _STOPWORDS:
                counts_b[tok] = counts_b.get(tok, 0) + 1

    shared = set(counts_a) & set(counts_b)
    ranked = sorted(shared, key=lambda t: min(counts_a[t], counts_b[t]), reverse=True)
    return tuple(ranked[:max_terms])


def _snippet(text: str, max_chars: int = 180) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= max_chars else compact[: max_chars - 3].rstrip() + "..."


def find_exact_duplicates(store: IndexStore) -> ExactDuplicateReport:
    """Identify byte-identical files via SHA-256 hashes (read-only)."""
    raw_groups = store.find_exact_duplicate_groups()
    groups: list[ExactDuplicateGroup] = []
    total_dup_files = 0
    total_reclaimable = 0

    for files in raw_groups:
        size = files[0].size_bytes
        reclaimable = max(0, (len(files) - 1) * size)
        groups.append(
            ExactDuplicateGroup(
                sha256=files[0].sha256 or "",
                file_size_bytes=size,
                reclaimable_bytes=reclaimable,
                files=files,
            )
        )
        total_dup_files += len(files) - 1
        total_reclaimable += reclaimable

    return ExactDuplicateReport(
        groups=groups,
        total_duplicate_files=total_dup_files,
        total_reclaimable_bytes=total_reclaimable,
    )


def find_similar_documents(
    store: IndexStore,
    vector_store: VectorStore,
    *,
    doc_threshold: float = 0.78,
    chunk_threshold: float = 0.72,
    exclude_exact_duplicates: bool = True,
    max_pairs: int = 25,
    max_overlapping_sections: int = 3,
) -> list[SimilarDocumentPair]:
    """Find semantically similar documents using document-level and chunk-level cosines."""
    entries = build_document_embeddings(store, vector_store)
    n = len(entries)
    if n < 2:
        return []

    doc_matrix = np.vstack([e.doc_vector for e in entries])
    sim_matrix = doc_matrix @ doc_matrix.T

    candidates: list[tuple[float, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            score = float(sim_matrix[i, j])
            if score < doc_threshold:
                continue
            if (
                exclude_exact_duplicates
                and entries[i].file.sha256
                and entries[i].file.sha256 == entries[j].file.sha256
            ):
                continue
            candidates.append((score, i, j))

    candidates.sort(key=lambda item: item[0], reverse=True)
    results: list[SimilarDocumentPair] = []

    for doc_sim, idx_a, idx_b in candidates[:max_pairs]:
        ent_a = entries[idx_a]
        ent_b = entries[idx_b]

        chunk_sim_mat = ent_a.chunk_vectors @ ent_b.chunk_vectors.T
        flat_matches: list[tuple[float, int, int]] = []
        rows, cols = chunk_sim_mat.shape
        for r in range(rows):
            for c in range(cols):
                csim = float(chunk_sim_mat[r, c])
                if csim >= chunk_threshold:
                    flat_matches.append((csim, r, c))
        flat_matches.sort(key=lambda m: m[0], reverse=True)

        overlaps: list[OverlappingSection] = []
        used_a: set[int] = set()
        used_b: set[int] = set()
        for csim, r, c in flat_matches:
            if r in used_a or c in used_b:
                continue
            used_a.add(r)
            used_b.add(c)
            ch_a = ent_a.chunks[r]
            ch_b = ent_b.chunks[c]
            overlaps.append(
                OverlappingSection(
                    section_a=ch_a.page_or_section,
                    snippet_a=_snippet(ch_a.text),
                    section_b=ch_b.page_or_section,
                    snippet_b=_snippet(ch_b.text),
                    similarity=csim,
                )
            )
            if len(overlaps) >= max_overlapping_sections:
                break

        results.append(
            SimilarDocumentPair(
                file_a=ent_a.file,
                file_b=ent_b.file,
                doc_similarity=doc_sim,
                common_topics=_extract_shared_keywords(ent_a, ent_b),
                overlapping_sections=overlaps,
            )
        )

    return results
