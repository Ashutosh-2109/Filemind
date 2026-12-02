"""Hybrid search combining SQLite FTS5 BM25 and dense cosine retrieval via RRF."""

from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Literal, Sequence

from app.indexing.store import ChunkDetails, IndexStore
from app.retrieval.embeddings import Reranker, TextEmbedder
from app.retrieval.keyword import FTSKeywordSearcher, KeywordSearchResult
from app.retrieval.vector_store import VectorStore

_LEXICAL_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "get",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "that",
        "the",
        "these",
        "this",
        "those",
        "to",
        "was",
        "were",
        "what",
        "where",
        "which",
        "why",
        "with",
        "would",
        "you",
        "file",
        "files",
        "document",
        "documents",
        "doc",
        "docs",
        "note",
        "notes",
        "find",
        "show",
        "search",
        "about",
        "studied",
        "study",
    }
)


@dataclass(frozen=True)
class HybridSearchResult:
    """Unified ranked search result with provenance, snippet, and score breakdown."""

    file_id: int
    chunk_id: int
    path: str
    filename: str
    ext: str
    page_or_section: str | None
    snippet: str
    chunk_text: str
    score: float
    rrf_score: float
    fts_rank: int | None
    fts_score: float | None
    vector_rank: int | None
    vector_score: float | None
    rerank_score: float | None
    mtime_ns: int
    size_bytes: int
    matched_sections: tuple[str, ...] = ()


def _make_excerpt(text: str, max_chars: int = 260) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3].rstrip() + "..."


def _strip_stopwords(raw_query: str) -> str:
    tokens = re.findall(r"[^\W_]+", raw_query, flags=re.UNICODE)
    content = [t for t in tokens if t.casefold() not in _LEXICAL_STOPWORDS]
    return " ".join(content) if content else raw_query


class HybridRetriever:
    """Combines lexical FTS5 BM25 + dense vector store using Reciprocal Rank Fusion."""

    def __init__(
        self,
        store: IndexStore,
        keyword_searcher: FTSKeywordSearcher,
        vector_store: VectorStore,
        embedder: TextEmbedder,
        *,
        reranker: Reranker | None = None,
        rrf_k: int = 60,
        fts_weight: float = 1.0,
        vector_weight: float = 1.0,
        min_semantic_score: float = 0.0,
        min_rerank_score: float | None = None,
    ) -> None:
        self.store = store
        self.keyword_searcher = keyword_searcher
        self.vector_store = vector_store
        self.embedder = embedder
        self.reranker = reranker
        self.rrf_k = max(1, rrf_k)
        self.fts_weight = fts_weight
        self.vector_weight = vector_weight
        self.min_semantic_score = min_semantic_score
        self.min_rerank_score = min_rerank_score

    def _fetch_lexical_candidates(
        self,
        query: str,
        *,
        pool_size: int,
        extensions: Sequence[str] | None,
        modified_after_ns: int | None,
        file_id: int | None,
    ) -> list[KeywordSearchResult]:
        fetch_limit = pool_size * 3 if file_id is not None else pool_size
        exact_hits = self.keyword_searcher.search(
            query,
            limit=fetch_limit,
            extensions=extensions,
            modified_after_ns=modified_after_ns,
            match_mode="all",
        )
        seen_ids = {h.chunk_id for h in exact_hits}
        combined = list(exact_hits)

        if len(combined) < fetch_limit:
            stripped = _strip_stopwords(query)
            broad_hits = self.keyword_searcher.search(
                stripped,
                limit=fetch_limit,
                extensions=extensions,
                modified_after_ns=modified_after_ns,
                match_mode="any",
            )
            for hit in broad_hits:
                if hit.chunk_id not in seen_ids:
                    seen_ids.add(hit.chunk_id)
                    combined.append(hit)
                    if len(combined) >= fetch_limit:
                        break

        if file_id is not None:
            combined = [h for h in combined if h.file_id == file_id]
        return combined[:pool_size]

    def _fetch_semantic_candidates(
        self,
        query: str,
        *,
        target_files: int,
        pool_size: int,
        group_by_file: bool,
        extensions: Sequence[str] | None,
        modified_after_ns: int | None,
        file_id: int | None,
        min_sem: float,
    ) -> list[tuple[int, float, ChunkDetails]]:
        if self.vector_store.count <= 0:
            return []

        q_vec = self.embedder.embed_query(query)
        has_filters = bool(extensions or modified_after_ns is not None or file_id is not None)
        max_expand = min(self.vector_store.count, max(pool_size * 8, target_files * 40, 400))
        top_k = min(
            self.vector_store.count,
            pool_size * (4 if has_filters else (2 if group_by_file else 1)),
        )

        # Dynamically expand vector candidate fetch if one large multi-chunk doc dominates top chunks.
        filtered_hits: list[tuple[int, float, ChunkDetails]] = []
        distinct_files: set[int] = set()

        for _attempt in range(3):
            raw_vec = self.vector_store.search(q_vec, top_k=top_k)
            valid_raw = [(cid, sim) for cid, sim in raw_vec if sim >= min_sem]
            if not valid_raw:
                return []

            details_map = self.store.fetch_chunk_details(
                [cid for cid, _ in valid_raw],
                extensions=extensions,
                modified_after_ns=modified_after_ns,
                file_id=file_id,
            )
            filtered_hits = []
            distinct_files = set()
            for cid, sim in valid_raw:
                detail = details_map.get(cid)
                if detail is not None:
                    filtered_hits.append((cid, sim, detail))
                    distinct_files.add(detail.file_id)

            if not group_by_file:
                return filtered_hits[:pool_size]
            if len(distinct_files) >= target_files or top_k >= max_expand or len(raw_vec) < top_k:
                break
            top_k = min(max_expand, top_k * 3)

        return filtered_hits

    @staticmethod
    def _collapse_by_file(
        candidates: Sequence[HybridSearchResult],
    ) -> list[HybridSearchResult]:
        grouped: dict[int, HybridSearchResult] = {}
        sections_by_file: dict[int, list[str]] = {}
        ordered_files: list[int] = []

        for item in candidates:
            if item.page_or_section:
                sec_list = sections_by_file.setdefault(item.file_id, [])
                if item.page_or_section not in sec_list:
                    sec_list.append(item.page_or_section)
            if item.file_id not in grouped:
                grouped[item.file_id] = item
                ordered_files.append(item.file_id)

        return [
            replace(grouped[fid], matched_sections=tuple(sections_by_file.get(fid, ())))
            for fid in ordered_files
        ]

    def search(
        self,
        query: str,
        *,
        limit: int = 20,
        mode: Literal["hybrid", "keyword", "semantic"] = "hybrid",
        extensions: Sequence[str] | None = None,
        modified_after_ns: int | None = None,
        file_id: int | None = None,
        group_by_file: bool = True,
        use_reranker: bool = False,
        candidate_pool: int = 40,
        min_semantic_score: float | None = None,
    ) -> list[HybridSearchResult]:
        """Search indexed chunks using keyword, semantic, or RRF hybrid retrieval."""
        cleaned_query = query.strip()
        if not cleaned_query or limit <= 0:
            return []

        eff_min_sem = self.min_semantic_score if min_semantic_score is None else min_semantic_score
        pool = max(candidate_pool, limit * (8 if group_by_file else 4))

        fts_hits: list[KeywordSearchResult] = []
        if mode in ("hybrid", "keyword"):
            fts_hits = self._fetch_lexical_candidates(
                cleaned_query,
                pool_size=pool,
                extensions=extensions,
                modified_after_ns=modified_after_ns,
                file_id=file_id,
            )

        vec_hits: list[tuple[int, float, ChunkDetails]] = []
        if mode in ("hybrid", "semantic"):
            vec_hits = self._fetch_semantic_candidates(
                cleaned_query,
                target_files=limit,
                pool_size=pool,
                group_by_file=group_by_file,
                extensions=extensions,
                modified_after_ns=modified_after_ns,
                file_id=file_id,
                min_sem=eff_min_sem,
            )

        fts_by_id: dict[int, tuple[int, KeywordSearchResult]] = {
            hit.chunk_id: (rank, hit) for rank, hit in enumerate(fts_hits, start=1)
        }
        vec_by_id: dict[int, tuple[int, float, ChunkDetails]] = {
            cid: (rank, sim, detail) for rank, (cid, sim, detail) in enumerate(vec_hits, start=1)
        }

        all_chunk_ids = list(dict.fromkeys([*fts_by_id.keys(), *vec_by_id.keys()]))
        if not all_chunk_ids:
            return []

        candidates: list[HybridSearchResult] = []
        for cid in all_chunk_ids:
            fts_entry = fts_by_id.get(cid)
            vec_entry = vec_by_id.get(cid)

            rrf = 0.0
            if fts_entry is not None:
                rrf += self.fts_weight / (self.rrf_k + fts_entry[0])
            if vec_entry is not None:
                rrf += self.vector_weight / (self.rrf_k + vec_entry[0])

            if mode == "keyword" and fts_entry is not None:
                primary_score = fts_entry[1].score
            elif mode == "semantic" and vec_entry is not None:
                primary_score = vec_entry[1]
            else:
                primary_score = rrf

            if fts_entry is not None:
                hit = fts_entry[1]
                file_id_val = hit.file_id
                path_val = hit.path
                filename_val = hit.filename
                ext_val = hit.ext
                section_val = hit.page_or_section
                snippet_val = hit.snippet
                text_val = hit.chunk_text
                mtime_val = hit.mtime_ns
                size_val = hit.size_bytes
            else:
                assert vec_entry is not None
                detail = vec_entry[2]
                file_id_val = detail.file_id
                path_val = detail.path
                filename_val = detail.filename
                ext_val = detail.ext
                section_val = detail.page_or_section
                snippet_val = _make_excerpt(detail.text)
                text_val = detail.text
                mtime_val = detail.mtime_ns
                size_val = detail.size_bytes

            candidates.append(
                HybridSearchResult(
                    file_id=file_id_val,
                    chunk_id=cid,
                    path=path_val,
                    filename=filename_val,
                    ext=ext_val,
                    page_or_section=section_val,
                    snippet=snippet_val,
                    chunk_text=text_val,
                    score=primary_score,
                    rrf_score=rrf,
                    fts_rank=fts_entry[0] if fts_entry else None,
                    fts_score=fts_entry[1].score if fts_entry else None,
                    vector_rank=vec_entry[0] if vec_entry else None,
                    vector_score=vec_entry[1] if vec_entry else None,
                    rerank_score=None,
                    mtime_ns=mtime_val,
                    size_bytes=size_val,
                )
            )

        candidates.sort(key=lambda r: r.score, reverse=True)
        ranked = self._collapse_by_file(candidates) if group_by_file else candidates

        if use_reranker and self.reranker is not None and ranked:
            rerank_window = min(max(limit * 2, 30), len(ranked))
            head = ranked[:rerank_window]
            tail = ranked[rerank_window:]
            rerank_scores = self.reranker.score(
                cleaned_query, [c.chunk_text for c in head]
            )
            reranked = [
                replace(item, score=r_score, rerank_score=r_score)
                for item, r_score in zip(head, rerank_scores)
                if self.min_rerank_score is None or r_score >= self.min_rerank_score
            ]
            reranked.sort(key=lambda r: r.score, reverse=True)
            ranked = reranked if self.min_rerank_score is not None else (reranked + tail)

        return ranked[:limit]
