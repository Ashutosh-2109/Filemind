"""Hybrid search combining SQLite FTS5 BM25 and dense cosine retrieval via RRF."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

from app.indexing.store import ChunkDetails, IndexStore
from app.retrieval.embeddings import Reranker, TextEmbedder
from app.retrieval.keyword import FTSKeywordSearcher, KeywordSearchResult
from app.retrieval.vector_store import VectorStore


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
    ) -> None:
        self.store = store
        self.keyword_searcher = keyword_searcher
        self.vector_store = vector_store
        self.embedder = embedder
        self.reranker = reranker
        self.rrf_k = max(1, rrf_k)
        self.fts_weight = fts_weight
        self.vector_weight = vector_weight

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
            broad_hits = self.keyword_searcher.search(
                query,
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

    def search(
        self,
        query: str,
        *,
        limit: int = 10,
        mode: Literal["hybrid", "keyword", "semantic"] = "hybrid",
        extensions: Sequence[str] | None = None,
        modified_after_ns: int | None = None,
        file_id: int | None = None,
        group_by_file: bool = True,
        use_reranker: bool = False,
        candidate_pool: int = 30,
    ) -> list[HybridSearchResult]:
        """Search indexed chunks using keyword, semantic, or RRF hybrid retrieval."""
        cleaned_query = query.strip()
        if not cleaned_query or limit <= 0:
            return []

        pool = max(candidate_pool, limit * 4)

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
        if mode in ("hybrid", "semantic") and self.vector_store.count > 0:
            q_vec = self.embedder.embed_query(cleaned_query)
            # Over-fetch so SQLite metadata filters (extension/recency/file_id) still yield enough hits.
            overfetch = pool * 4 if (extensions or modified_after_ns is not None or file_id is not None) else pool
            raw_vec = self.vector_store.search(q_vec, top_k=overfetch)
            details_map = self.store.fetch_chunk_details(
                [cid for cid, _ in raw_vec],
                extensions=extensions,
                modified_after_ns=modified_after_ns,
                file_id=file_id,
            )
            for cid, sim in raw_vec:
                detail = details_map.get(cid)
                if detail is not None:
                    vec_hits.append((cid, sim, detail))
                    if len(vec_hits) >= pool:
                        break

        # Build fused score records keyed by chunk_id.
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

        if use_reranker and self.reranker is not None and candidates:
            top_for_rerank = candidates[: min(20, len(candidates))]
            rerank_scores = self.reranker.score(
                cleaned_query, [c.chunk_text for c in top_for_rerank]
            )
            reranked: list[HybridSearchResult] = []
            for item, r_score in zip(top_for_rerank, rerank_scores):
                reranked.append(
                    HybridSearchResult(
                        file_id=item.file_id,
                        chunk_id=item.chunk_id,
                        path=item.path,
                        filename=item.filename,
                        ext=item.ext,
                        page_or_section=item.page_or_section,
                        snippet=item.snippet,
                        chunk_text=item.chunk_text,
                        score=r_score,
                        rrf_score=item.rrf_score,
                        fts_rank=item.fts_rank,
                        fts_score=item.fts_score,
                        vector_rank=item.vector_rank,
                        vector_score=item.vector_score,
                        rerank_score=r_score,
                        mtime_ns=item.mtime_ns,
                        size_bytes=item.size_bytes,
                    )
                )
            reranked.sort(key=lambda r: r.score, reverse=True)
            candidates = reranked + candidates[len(top_for_rerank) :]

        if not group_by_file:
            return candidates[:limit]

        # Collapse multiple chunk hits per document while tracking all matched sections.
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

        results: list[HybridSearchResult] = []
        for fid in ordered_files[:limit]:
            best = grouped[fid]
            sections = tuple(sections_by_file.get(fid, ()))
            results.append(
                HybridSearchResult(
                    file_id=best.file_id,
                    chunk_id=best.chunk_id,
                    path=best.path,
                    filename=best.filename,
                    ext=best.ext,
                    page_or_section=best.page_or_section,
                    snippet=best.snippet,
                    chunk_text=best.chunk_text,
                    score=best.score,
                    rrf_score=best.rrf_score,
                    fts_rank=best.fts_rank,
                    fts_score=best.fts_score,
                    vector_rank=best.vector_rank,
                    vector_score=best.vector_score,
                    rerank_score=best.rerank_score,
                    mtime_ns=best.mtime_ns,
                    size_bytes=best.size_bytes,
                    matched_sections=sections,
                )
            )
        return results
