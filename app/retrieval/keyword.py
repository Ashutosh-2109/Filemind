"""SQLite FTS5 BM25 keyword retrieval with safe query sanitization and metadata filtering."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Sequence

from app.indexing.store import IndexStore


@dataclass(frozen=True)
class KeywordSearchResult:
    """Single chunk hit returned from SQLite FTS5 keyword search."""

    file_id: int
    chunk_id: int
    path: str
    filename: str
    ext: str
    page_or_section: str | None
    snippet: str
    chunk_text: str
    score: float
    mtime_ns: int
    size_bytes: int


def sanitize_fts_query(raw_query: str, *, match_mode: Literal["all", "any"] = "all") -> str:
    """Convert raw user text into a safe FTS5 MATCH expression.

    Quoting individual tokens prevents FTS5 syntax errors on operators like
    AND/OR/NOT, hyphens ('SHA-256'), punctuation ('C++'), or unbalanced quotes.
    """
    tokens = re.findall(r"[^\W_]+", raw_query, flags=re.UNICODE)
    if not tokens:
        return ""
    quoted = [f'"{tok}"' for tok in tokens]
    joiner = " AND " if match_mode == "all" else " OR "
    return joiner.join(quoted)


class FTSKeywordSearcher:
    """Executes BM25-ranked keyword queries over SQLite FTS5."""

    def __init__(self, store: IndexStore) -> None:
        self.store = store

    def search(
        self,
        query: str,
        *,
        limit: int = 10,
        extensions: Sequence[str] | None = None,
        modified_after_ns: int | None = None,
        match_mode: Literal["all", "any"] = "all",
    ) -> list[KeywordSearchResult]:
        """Search indexed chunks and filenames using FTS5 BM25 ranking."""
        fts_expr = sanitize_fts_query(query, match_mode=match_mode)
        if not fts_expr or limit <= 0:
            return []

        where_clauses = ["chunks_fts MATCH ?", "f.status = 'indexed'"]
        params: list[object] = [fts_expr]

        if extensions:
            norm_exts = [
                ext.casefold() if ext.startswith(".") else f".{ext.casefold()}"
                for ext in extensions
            ]
            placeholders = ", ".join("?" for _ in norm_exts)
            where_clauses.append(f"f.ext IN ({placeholders})")
            params.extend(norm_exts)

        if modified_after_ns is not None:
            where_clauses.append("f.mtime_ns >= ?")
            params.append(modified_after_ns)

        params.append(limit)
        where_sql = " AND ".join(where_clauses)

        # Weight body text (1.0), filename (2.0), and section label (1.2).
        # SQLite bm25() returns smaller (more negative) values for better matches.
        sql = f"""
            SELECT
                f.id AS file_id,
                c.id AS chunk_id,
                f.path AS path,
                f.filename AS filename,
                f.ext AS ext,
                c.page_or_section AS page_or_section,
                snippet(chunks_fts, 0, '[', ']', '...', 24) AS snippet,
                c.text AS chunk_text,
                -bm25(chunks_fts, 1.0, 2.0, 1.2) AS score,
                f.mtime_ns AS mtime_ns,
                f.size_bytes AS size_bytes
            FROM chunks_fts
            JOIN chunks AS c ON c.id = chunks_fts.rowid
            JOIN files AS f ON f.id = c.file_id
            WHERE {where_sql}
            ORDER BY bm25(chunks_fts, 1.0, 2.0, 1.2) ASC
            LIMIT ?;
        """

        with self.store.connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        return [
            KeywordSearchResult(
                file_id=int(r["file_id"]),
                chunk_id=int(r["chunk_id"]),
                path=str(r["path"]),
                filename=str(r["filename"]),
                ext=str(r["ext"]),
                page_or_section=str(r["page_or_section"]) if r["page_or_section"] else None,
                snippet=str(r["snippet"]),
                chunk_text=str(r["chunk_text"]),
                score=float(r["score"]),
                mtime_ns=int(r["mtime_ns"]),
                size_bytes=int(r["size_bytes"]),
            )
            for r in rows
        ]
