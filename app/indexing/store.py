"""Persistent SQLite (WAL) + FTS5 metadata, chunk, and indexing run store."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Sequence

from app.document_processing.models import DocumentChunk


def normalize_win_path(path: Path) -> str:
    """Canonicalize path string for case-insensitive Windows uniqueness lookups."""
    return os.path.normcase(str(path.resolve()))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class FileRecord:
    """Stored metadata row from the SQLite `files` table."""

    id: int
    root_id: int
    path: str
    norm_path: str
    filename: str
    ext: str
    size_bytes: int
    mtime_ns: int
    sha256: str | None
    status: str
    error_message: str | None
    retry_count: int
    last_indexed_at: str | None


@dataclass(frozen=True)
class IndexStats:
    """Aggregate counts across Filemind's persistent index."""

    total_files: int
    indexed_files: int
    needs_ocr_files: int
    failed_files: int
    skipped_files: int
    deleted_files: int
    total_chunks: int
    pending_embeddings: int
    pending_vector_deletes: int
    timed_out_files: int = 0


@dataclass(frozen=True)
class ChunkDetails:
    """Joined chunk and parent file metadata for vector/hybrid retrieval results."""

    chunk_id: int
    file_id: int
    path: str
    filename: str
    ext: str
    page_or_section: str | None
    text: str
    mtime_ns: int
    size_bytes: int


@dataclass(frozen=True)
class TopicRecord:
    """Stored virtual topic collection from the SQLite `topics` table."""

    id: int
    name: str
    method: str
    keywords: tuple[str, ...]
    doc_count: int
    created_at_utc: str


class IndexStore:
    """ACID SQLite store managing indexed files, chunks, FTS5, and run checkpoints."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Open a SQLite connection configured with WAL mode and close deterministically."""
        conn = sqlite3.connect(self.database_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS approved_roots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    path TEXT NOT NULL UNIQUE,
                    added_at_utc TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS indexing_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    started_at_utc TEXT NOT NULL,
                    finished_at_utc TEXT,
                    status TEXT NOT NULL,
                    files_scanned INTEGER NOT NULL DEFAULT 0,
                    files_indexed INTEGER NOT NULL DEFAULT 0,
                    files_skipped_unchanged INTEGER NOT NULL DEFAULT 0,
                    files_moved INTEGER NOT NULL DEFAULT 0,
                    files_deleted INTEGER NOT NULL DEFAULT 0,
                    files_failed INTEGER NOT NULL DEFAULT 0,
                    last_checkpoint_path TEXT,
                    notes TEXT
                );

                CREATE TABLE IF NOT EXISTS files (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    root_id INTEGER NOT NULL REFERENCES approved_roots(id),
                    path TEXT NOT NULL UNIQUE,
                    norm_path TEXT NOT NULL UNIQUE,
                    filename TEXT NOT NULL,
                    ext TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    sha256 TEXT,
                    status TEXT NOT NULL,
                    error_message TEXT,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    last_indexed_at TEXT,
                    last_run_id INTEGER,
                    topic_id INTEGER
                );

                CREATE INDEX IF NOT EXISTS idx_files_sha256 ON files(sha256);
                CREATE INDEX IF NOT EXISTS idx_files_status ON files(status);
                CREATE INDEX IF NOT EXISTS idx_files_ext ON files(ext);
                CREATE INDEX IF NOT EXISTS idx_files_mtime ON files(mtime_ns DESC);
                CREATE INDEX IF NOT EXISTS idx_files_root ON files(root_id);

                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    page_or_section TEXT,
                    char_start INTEGER NOT NULL,
                    char_end INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    embedded INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(file_id, chunk_index)
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_file_id ON chunks(file_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_embedded ON chunks(embedded);

                -- Regular FTS5 table synced manually with chunks.id as rowid so
                -- filename + section + text can be BM25-weighted and cleanly deleted.
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    text,
                    filename,
                    page_or_section,
                    tokenize='porter unicode61'
                );

                -- Tracks chunk IDs deleted/replaced so M3 VectorStore stays synchronized.
                CREATE TABLE IF NOT EXISTS vector_tombstones (
                    chunk_id INTEGER PRIMARY KEY,
                    created_at_utc TEXT NOT NULL
                );

                -- Virtual topic collections created by M5 without moving files on disk.
                CREATE TABLE IF NOT EXISTS topics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    method TEXT NOT NULL,
                    keywords_json TEXT NOT NULL DEFAULT '[]',
                    doc_count INTEGER NOT NULL DEFAULT 0,
                    created_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS file_topics (
                    file_id INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
                    topic_id INTEGER NOT NULL REFERENCES topics(id) ON DELETE CASCADE,
                    confidence REAL NOT NULL DEFAULT 1.0,
                    assigned_at_utc TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def _row_to_file(row: sqlite3.Row) -> FileRecord:
        return FileRecord(
            id=int(row["id"]),
            root_id=int(row["root_id"]),
            path=str(row["path"]),
            norm_path=str(row["norm_path"]),
            filename=str(row["filename"]),
            ext=str(row["ext"]),
            size_bytes=int(row["size_bytes"]),
            mtime_ns=int(row["mtime_ns"]),
            sha256=str(row["sha256"]) if row["sha256"] else None,
            status=str(row["status"]),
            error_message=str(row["error_message"]) if row["error_message"] else None,
            retry_count=int(row["retry_count"]),
            last_indexed_at=str(row["last_indexed_at"]) if row["last_indexed_at"] else None,
        )

    def ensure_root(self, root_path: Path) -> int:
        canonical = str(root_path.resolve())
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO approved_roots (path, added_at_utc, active)
                VALUES (?, ?, 1)
                ON CONFLICT(path) DO UPDATE SET active = 1;
                """,
                (canonical, _utc_now()),
            )
            row = conn.execute(
                "SELECT id FROM approved_roots WHERE path = ?;", (canonical,)
            ).fetchone()
            assert row is not None
            return int(row["id"])

    def get_root_id(self, root_path: Path) -> int | None:
        """Look up an existing approved root ID without creating a new row."""
        canonical = str(root_path.resolve())
        with self.connect() as conn:
            row = conn.execute(
                "SELECT id FROM approved_roots WHERE path = ?;", (canonical,)
            ).fetchone()
            return int(row["id"]) if row is not None else None

    def get_file_by_norm_path(self, norm_path: str) -> FileRecord | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM files WHERE norm_path = ?;", (norm_path,)
            ).fetchone()
            return self._row_to_file(row) if row else None

    def find_files_by_sha256(
        self, sha256: str, *, exclude_norm_path: str | None = None
    ) -> list[FileRecord]:
        with self.connect() as conn:
            if exclude_norm_path is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM files
                    WHERE sha256 = ? AND status = 'indexed' AND norm_path != ?;
                    """,
                    (sha256, exclude_norm_path),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM files WHERE sha256 = ? AND status = 'indexed';",
                    (sha256,),
                ).fetchall()
            return [self._row_to_file(r) for r in rows]

    def _delete_chunks_for_file(self, conn: sqlite3.Connection, file_id: int) -> None:
        old_rows = conn.execute(
            "SELECT id, embedded FROM chunks WHERE file_id = ?;", (file_id,)
        ).fetchall()
        if not old_rows:
            return
        now = _utc_now()
        for row in old_rows:
            cid = int(row["id"])
            conn.execute("DELETE FROM chunks_fts WHERE rowid = ?;", (cid,))
            if int(row["embedded"]) == 1:
                conn.execute(
                    "INSERT OR IGNORE INTO vector_tombstones (chunk_id, created_at_utc) VALUES (?, ?);",
                    (cid, now),
                )
        conn.execute("DELETE FROM chunks WHERE file_id = ?;", (file_id,))

    def upsert_indexed_file(
        self,
        *,
        root_id: int,
        path: Path,
        size_bytes: int,
        mtime_ns: int,
        sha256: str,
        chunks: Sequence[DocumentChunk],
        run_id: int,
    ) -> tuple[int, list[int]]:
        """Persist a file and atomically replace its chunks and FTS5 entries."""
        norm_path = normalize_win_path(path)
        canonical_str = str(path.resolve())
        filename = path.name
        ext = path.suffix.casefold()
        now = _utc_now()

        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO files (
                    root_id, path, norm_path, filename, ext, size_bytes, mtime_ns,
                    sha256, status, error_message, retry_count, last_indexed_at, last_run_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'indexed', NULL, 0, ?, ?)
                ON CONFLICT(norm_path) DO UPDATE SET
                    root_id = excluded.root_id,
                    path = excluded.path,
                    filename = excluded.filename,
                    ext = excluded.ext,
                    size_bytes = excluded.size_bytes,
                    mtime_ns = excluded.mtime_ns,
                    sha256 = excluded.sha256,
                    status = 'indexed',
                    error_message = NULL,
                    retry_count = 0,
                    last_indexed_at = excluded.last_indexed_at,
                    last_run_id = excluded.last_run_id;
                """,
                (
                    root_id,
                    canonical_str,
                    norm_path,
                    filename,
                    ext,
                    size_bytes,
                    mtime_ns,
                    sha256,
                    now,
                    run_id,
                ),
            )
            file_row = conn.execute(
                "SELECT id FROM files WHERE norm_path = ?;", (norm_path,)
            ).fetchone()
            assert file_row is not None
            file_id = int(file_row["id"])

            self._delete_chunks_for_file(conn, file_id)

            inserted_ids: list[int] = []
            for chunk in chunks:
                cur = conn.execute(
                    """
                    INSERT INTO chunks (
                        file_id, chunk_index, page_or_section, char_start, char_end, text, embedded
                    ) VALUES (?, ?, ?, ?, ?, ?, 0);
                    """,
                    (
                        file_id,
                        chunk.chunk_index,
                        chunk.page_or_section,
                        chunk.char_start,
                        chunk.char_end,
                        chunk.text,
                    ),
                )
                chunk_id = int(cur.lastrowid)
                inserted_ids.append(chunk_id)
                conn.execute(
                    """
                    INSERT INTO chunks_fts (rowid, text, filename, page_or_section)
                    VALUES (?, ?, ?, ?);
                    """,
                    (chunk_id, chunk.text, filename, chunk.page_or_section or ""),
                )

            return file_id, inserted_ids

    def mark_file_status(
        self,
        *,
        root_id: int,
        path: Path,
        size_bytes: int,
        mtime_ns: int,
        status: str,
        run_id: int,
        sha256: str | None = None,
        error_message: str | None = None,
        increment_retry: bool = False,
    ) -> int:
        """Record non-indexed statuses ('failed', 'needs_ocr', 'skipped_size', 'skipped_cloud')."""
        norm_path = normalize_win_path(path)
        canonical_str = str(path.resolve()) if path.exists() else str(path)
        filename = path.name
        ext = path.suffix.casefold()
        retry_delta = 1 if increment_retry else 0

        with self.connect() as conn:
            existing = conn.execute(
                "SELECT id, retry_count FROM files WHERE norm_path = ?;", (norm_path,)
            ).fetchone()
            new_retry = (int(existing["retry_count"]) + retry_delta) if existing else retry_delta

            conn.execute(
                """
                INSERT INTO files (
                    root_id, path, norm_path, filename, ext, size_bytes, mtime_ns,
                    sha256, status, error_message, retry_count, last_indexed_at, last_run_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(norm_path) DO UPDATE SET
                    root_id = excluded.root_id,
                    path = excluded.path,
                    size_bytes = excluded.size_bytes,
                    mtime_ns = excluded.mtime_ns,
                    sha256 = COALESCE(excluded.sha256, files.sha256),
                    status = excluded.status,
                    error_message = excluded.error_message,
                    retry_count = ?,
                    last_indexed_at = excluded.last_indexed_at,
                    last_run_id = excluded.last_run_id;
                """,
                (
                    root_id,
                    canonical_str,
                    norm_path,
                    filename,
                    ext,
                    size_bytes,
                    mtime_ns,
                    sha256,
                    status,
                    error_message,
                    new_retry,
                    _utc_now(),
                    run_id,
                    new_retry,
                ),
            )
            row = conn.execute(
                "SELECT id FROM files WHERE norm_path = ?;", (norm_path,)
            ).fetchone()
            assert row is not None
            file_id = int(row["id"])
            self._delete_chunks_for_file(conn, file_id)
            return file_id

    def reattach_moved_file(
        self,
        *,
        file_id: int,
        root_id: int,
        new_path: Path,
        mtime_ns: int,
        run_id: int,
    ) -> None:
        """Update path/filename metadata on a moved/renamed file without re-chunking."""
        canonical_str = str(new_path.resolve())
        norm_path = normalize_win_path(new_path)
        new_filename = new_path.name
        ext = new_path.suffix.casefold()

        with self.connect() as conn:
            # Remove any stale deleted/failed row colliding at destination path first.
            colliding = conn.execute(
                "SELECT id FROM files WHERE norm_path = ? AND id != ?;", (norm_path, file_id)
            ).fetchone()
            if colliding is not None:
                cid = int(colliding["id"])
                self._delete_chunks_for_file(conn, cid)
                conn.execute("DELETE FROM files WHERE id = ?;", (cid,))

            conn.execute(
                """
                UPDATE files
                SET root_id = ?, path = ?, norm_path = ?, filename = ?, ext = ?,
                    mtime_ns = ?, status = 'indexed', error_message = NULL,
                    last_indexed_at = ?, last_run_id = ?
                WHERE id = ?;
                """,
                (
                    root_id,
                    canonical_str,
                    norm_path,
                    new_filename,
                    ext,
                    mtime_ns,
                    _utc_now(),
                    run_id,
                    file_id,
                ),
            )
            # Re-sync filename column inside FTS5 for existing chunks.
            chunk_rows = conn.execute(
                "SELECT id, text, page_or_section FROM chunks WHERE file_id = ?;",
                (file_id,),
            ).fetchall()
            for crow in chunk_rows:
                cid = int(crow["id"])
                conn.execute("DELETE FROM chunks_fts WHERE rowid = ?;", (cid,))
                conn.execute(
                    """
                    INSERT INTO chunks_fts (rowid, text, filename, page_or_section)
                    VALUES (?, ?, ?, ?);
                    """,
                    (cid, crow["text"], new_filename, crow["page_or_section"] or ""),
                )

    def touch_file_mtime(self, file_id: int, mtime_ns: int, run_id: int) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE files SET mtime_ns = ?, last_run_id = ?, last_indexed_at = ? WHERE id = ?;",
                (mtime_ns, run_id, _utc_now(), file_id),
            )

    def list_active_files_under_root(self, root_id: int) -> list[FileRecord]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM files WHERE root_id = ? AND status != 'deleted';",
                (root_id,),
            ).fetchall()
            return [self._row_to_file(r) for r in rows]

    def mark_files_deleted(self, file_ids: Sequence[int]) -> int:
        if not file_ids:
            return 0
        with self.connect() as conn:
            for fid in file_ids:
                self._delete_chunks_for_file(conn, fid)
                conn.execute(
                    "UPDATE files SET status = 'deleted', last_indexed_at = ? WHERE id = ?;",
                    (_utc_now(), fid),
                )
        return len(file_ids)

    def purge_inactive_root_files(self, active_root_ids: Sequence[int]) -> int:
        """Mark files under deactivated/removed approved roots as deleted with tombstones."""
        with self.connect() as conn:
            if active_root_ids:
                placeholders = ",".join("?" for _ in active_root_ids)
                conn.execute(
                    f"UPDATE approved_roots SET active = 0 WHERE id NOT IN ({placeholders});",
                    tuple(active_root_ids),
                )
                rows = conn.execute(
                    f"SELECT id FROM files WHERE status != 'deleted' AND root_id NOT IN ({placeholders});",
                    tuple(active_root_ids),
                ).fetchall()
            else:
                conn.execute("UPDATE approved_roots SET active = 0;")
                rows = conn.execute(
                    "SELECT id FROM files WHERE status != 'deleted';"
                ).fetchall()
            stale_ids = [int(r["id"]) for r in rows]
        return self.mark_files_deleted(stale_ids)

    def start_run(self, notes: str | None = None) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO indexing_runs (started_at_utc, status, notes) VALUES (?, 'running', ?);",
                (_utc_now(), notes),
            )
            return int(cur.lastrowid)

    def update_run_checkpoint(
        self,
        run_id: int,
        *,
        files_scanned: int,
        files_indexed: int,
        files_skipped_unchanged: int,
        files_moved: int,
        files_deleted: int,
        files_failed: int,
        last_checkpoint_path: str | None = None,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE indexing_runs
                SET files_scanned = ?, files_indexed = ?, files_skipped_unchanged = ?,
                    files_moved = ?, files_deleted = ?, files_failed = ?,
                    last_checkpoint_path = COALESCE(?, last_checkpoint_path)
                WHERE id = ?;
                """,
                (
                    files_scanned,
                    files_indexed,
                    files_skipped_unchanged,
                    files_moved,
                    files_deleted,
                    files_failed,
                    last_checkpoint_path,
                    run_id,
                ),
            )

    def finish_run(self, run_id: int, *, status: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE indexing_runs SET finished_at_utc = ?, status = ? WHERE id = ?;",
                (_utc_now(), status, run_id),
            )

    def get_failed_files(self) -> list[FileRecord]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM files WHERE status IN ('failed', 'needs_ocr', 'timeout') ORDER BY path;"
            ).fetchall()
            return [self._row_to_file(r) for r in rows]

    def get_stats(self) -> IndexStats:
        with self.connect() as conn:
            counts = {
                row["status"]: int(row["cnt"])
                for row in conn.execute(
                    "SELECT status, COUNT(*) AS cnt FROM files GROUP BY status;"
                ).fetchall()
            }
            chunk_row = conn.execute(
                "SELECT COUNT(*) AS total, SUM(CASE WHEN embedded = 0 THEN 1 ELSE 0 END) AS pending FROM chunks;"
            ).fetchone()
            tomb_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM vector_tombstones;"
            ).fetchone()

        total_files = sum(counts.values())
        return IndexStats(
            total_files=total_files,
            indexed_files=counts.get("indexed", 0),
            needs_ocr_files=counts.get("needs_ocr", 0),
            failed_files=counts.get("failed", 0),
            timed_out_files=counts.get("timeout", 0),
            skipped_files=counts.get("skipped_size", 0) + counts.get("skipped_cloud", 0),
            deleted_files=counts.get("deleted", 0),
            total_chunks=int(chunk_row["total"] or 0),
            pending_embeddings=int(chunk_row["pending"] or 0),
            pending_vector_deletes=int(tomb_row["cnt"] or 0),
        )

    def fetch_pending_vector_tombstones(self, limit: int = 1000) -> list[int]:
        """Return chunk IDs removed from SQLite that must also be deleted from VectorStore."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT chunk_id FROM vector_tombstones ORDER BY chunk_id ASC LIMIT ?;",
                (limit,),
            ).fetchall()
            return [int(r["chunk_id"]) for r in rows]

    def clear_vector_tombstones(self, chunk_ids: Sequence[int]) -> None:
        """Delete processed vector tombstones after VectorStore has persisted removals."""
        if not chunk_ids:
            return
        placeholders = ", ".join("?" for _ in chunk_ids)
        with self.connect() as conn:
            conn.execute(
                f"DELETE FROM vector_tombstones WHERE chunk_id IN ({placeholders});",
                [int(cid) for cid in chunk_ids],
            )

    def fetch_unembedded_chunks(
        self,
        limit: int = 256,
        *,
        after_id: int = 0,
    ) -> list[tuple[int, str]]:
        """Return (chunk_id, text) pairs awaiting vector embedding for indexed files."""
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT c.id, c.text
                FROM chunks AS c
                JOIN files AS f ON f.id = c.file_id
                WHERE c.embedded = 0 AND f.status = 'indexed' AND c.id > ?
                ORDER BY c.id ASC
                LIMIT ?;
                """,
                (after_id, limit),
            ).fetchall()
            return [(int(r["id"]), str(r["text"])) for r in rows]

    def mark_chunks_embedded(self, chunk_ids: Sequence[int]) -> None:
        """Mark chunks as persisted inside the vector store."""
        if not chunk_ids:
            return
        placeholders = ", ".join("?" for _ in chunk_ids)
        with self.connect() as conn:
            conn.execute(
                f"UPDATE chunks SET embedded = 1 WHERE id IN ({placeholders});",
                [int(cid) for cid in chunk_ids],
            )

    def reset_all_embedded_flags(self) -> None:
        """Mark all chunks unembedded and clear tombstones (used on full vector rebuild)."""
        with self.connect() as conn:
            conn.execute("UPDATE chunks SET embedded = 0;")
            conn.execute("DELETE FROM vector_tombstones;")

    def get_file_by_id(self, file_id: int) -> FileRecord | None:
        """Fetch an active or historical FileRecord by its primary key ID."""
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM files WHERE id = ?;", (file_id,)).fetchone()
            return self._row_to_file(row) if row else None

    def list_recent_files(
        self,
        *,
        limit: int = 10,
        extensions: Sequence[str] | None = None,
        modified_after_ns: int | None = None,
    ) -> list[FileRecord]:
        """Return active indexed files sorted by modification timestamp descending."""
        if limit <= 0:
            return []
        where_clauses = ["status = 'indexed'"]
        params: list[object] = []

        if extensions:
            norm_exts = [
                ext.casefold() if ext.startswith(".") else f".{ext.casefold()}"
                for ext in extensions
            ]
            placeholders = ", ".join("?" for _ in norm_exts)
            where_clauses.append(f"ext IN ({placeholders})")
            params.extend(norm_exts)

        if modified_after_ns is not None:
            where_clauses.append("mtime_ns >= ?")
            params.append(modified_after_ns)

        params.append(limit)
        where_sql = " AND ".join(where_clauses)
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM files WHERE {where_sql} ORDER BY mtime_ns DESC LIMIT ?;",
                params,
            ).fetchall()
            return [self._row_to_file(r) for r in rows]

    def fetch_top_chunks_for_file(self, file_id: int, *, limit: int = 4) -> list[ChunkDetails]:
        """Return ordered chunks belonging to one indexed file for previews/comparisons."""
        if limit <= 0:
            return []
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    c.id AS chunk_id,
                    f.id AS file_id,
                    f.path AS path,
                    f.filename AS filename,
                    f.ext AS ext,
                    c.page_or_section AS page_or_section,
                    c.text AS text,
                    f.mtime_ns AS mtime_ns,
                    f.size_bytes AS size_bytes
                FROM chunks AS c
                JOIN files AS f ON f.id = c.file_id
                WHERE c.file_id = ? AND f.status = 'indexed'
                ORDER BY c.chunk_index ASC
                LIMIT ?;
                """,
                (file_id, limit),
            ).fetchall()
        return [
            ChunkDetails(
                chunk_id=int(r["chunk_id"]),
                file_id=int(r["file_id"]),
                path=str(r["path"]),
                filename=str(r["filename"]),
                ext=str(r["ext"]),
                page_or_section=str(r["page_or_section"]) if r["page_or_section"] else None,
                text=str(r["text"]),
                mtime_ns=int(r["mtime_ns"]),
                size_bytes=int(r["size_bytes"]),
            )
            for r in rows
        ]

    def fetch_chunk_window(
        self,
        file_id: int,
        *,
        center_chunk_id: int,
        radius_before: int = 1,
        radius_after: int = 2,
        max_chars: int = 2400,
    ) -> list[ChunkDetails]:
        """Return contiguous neighboring chunks around a match to avoid title-only context."""
        with self.connect() as conn:
            anchor = conn.execute(
                "SELECT chunk_index FROM chunks WHERE id = ? AND file_id = ?;",
                (center_chunk_id, file_id),
            ).fetchone()
            if anchor is None:
                return self.fetch_top_chunks_for_file(file_id, limit=3)

            idx = int(anchor["chunk_index"])
            lo = max(0, idx - max(0, radius_before))
            hi = idx + max(0, radius_after)
            rows = conn.execute(
                """
                SELECT
                    c.id AS chunk_id,
                    f.id AS file_id,
                    f.path AS path,
                    f.filename AS filename,
                    f.ext AS ext,
                    c.chunk_index AS chunk_index,
                    c.page_or_section AS page_or_section,
                    c.text AS text,
                    f.mtime_ns AS mtime_ns,
                    f.size_bytes AS size_bytes
                FROM chunks AS c
                JOIN files AS f ON f.id = c.file_id
                WHERE c.file_id = ? AND f.status = 'indexed' AND c.chunk_index BETWEEN ? AND ?
                ORDER BY c.chunk_index ASC;
                """,
                (file_id, lo, hi),
            ).fetchall()

        selected: list[ChunkDetails] = []
        used_chars = 0
        for r in rows:
            detail = ChunkDetails(
                chunk_id=int(r["chunk_id"]),
                file_id=int(r["file_id"]),
                path=str(r["path"]),
                filename=str(r["filename"]),
                ext=str(r["ext"]),
                page_or_section=str(r["page_or_section"]) if r["page_or_section"] else None,
                text=str(r["text"]),
                mtime_ns=int(r["mtime_ns"]),
                size_bytes=int(r["size_bytes"]),
            )
            if selected and used_chars + len(detail.text) > max_chars and detail.chunk_id != center_chunk_id:
                continue
            selected.append(detail)
            used_chars += len(detail.text)
        return selected

    def fetch_chunk_details(
        self,
        chunk_ids: Sequence[int],
        *,
        extensions: Sequence[str] | None = None,
        modified_after_ns: int | None = None,
        file_id: int | None = None,
    ) -> dict[int, ChunkDetails]:
        """Look up joined chunk + file metadata for active indexed chunks."""
        if not chunk_ids:
            return {}
        id_placeholders = ", ".join("?" for _ in chunk_ids)
        where_clauses = [f"c.id IN ({id_placeholders})", "f.status = 'indexed'"]
        params: list[object] = [int(cid) for cid in chunk_ids]

        if extensions:
            norm_exts = [
                ext.casefold() if ext.startswith(".") else f".{ext.casefold()}"
                for ext in extensions
            ]
            ext_placeholders = ", ".join("?" for _ in norm_exts)
            where_clauses.append(f"f.ext IN ({ext_placeholders})")
            params.extend(norm_exts)

        if modified_after_ns is not None:
            where_clauses.append("f.mtime_ns >= ?")
            params.append(modified_after_ns)

        if file_id is not None:
            where_clauses.append("f.id = ?")
            params.append(file_id)

        where_sql = " AND ".join(where_clauses)
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    c.id AS chunk_id,
                    f.id AS file_id,
                    f.path AS path,
                    f.filename AS filename,
                    f.ext AS ext,
                    c.page_or_section AS page_or_section,
                    c.text AS text,
                    f.mtime_ns AS mtime_ns,
                    f.size_bytes AS size_bytes
                FROM chunks AS c
                JOIN files AS f ON f.id = c.file_id
                WHERE {where_sql};
                """,
                params,
            ).fetchall()

        return {
            int(r["chunk_id"]): ChunkDetails(
                chunk_id=int(r["chunk_id"]),
                file_id=int(r["file_id"]),
                path=str(r["path"]),
                filename=str(r["filename"]),
                ext=str(r["ext"]),
                page_or_section=str(r["page_or_section"]) if r["page_or_section"] else None,
                text=str(r["text"]),
                mtime_ns=int(r["mtime_ns"]),
                size_bytes=int(r["size_bytes"]),
            )
            for r in rows
        }

    def find_exact_duplicate_groups(self) -> list[list[FileRecord]]:
        """Group active indexed files that share an identical SHA-256 content hash."""
        with self.connect() as conn:
            dup_hashes = conn.execute(
                """
                SELECT sha256
                FROM files
                WHERE status = 'indexed' AND sha256 IS NOT NULL
                GROUP BY sha256
                HAVING COUNT(*) > 1
                ORDER BY MAX(size_bytes) DESC;
                """
            ).fetchall()

            groups: list[list[FileRecord]] = []
            for hrow in dup_hashes:
                rows = conn.execute(
                    """
                    SELECT * FROM files
                    WHERE sha256 = ? AND status = 'indexed'
                    ORDER BY path ASC;
                    """,
                    (str(hrow["sha256"]),),
                ).fetchall()
                if len(rows) > 1:
                    groups.append([self._row_to_file(r) for r in rows])
            return groups

    def fetch_indexed_files_with_chunks(self) -> list[tuple[FileRecord, list[ChunkDetails]]]:
        """Return every active indexed file alongside its ordered chunks."""
        with self.connect() as conn:
            file_rows = conn.execute(
                "SELECT * FROM files WHERE status = 'indexed' ORDER BY id ASC;"
            ).fetchall()
            chunk_rows = conn.execute(
                """
                SELECT
                    c.id AS chunk_id,
                    f.id AS file_id,
                    f.path AS path,
                    f.filename AS filename,
                    f.ext AS ext,
                    c.page_or_section AS page_or_section,
                    c.text AS text,
                    f.mtime_ns AS mtime_ns,
                    f.size_bytes AS size_bytes
                FROM chunks AS c
                JOIN files AS f ON f.id = c.file_id
                WHERE f.status = 'indexed'
                ORDER BY c.file_id ASC, c.chunk_index ASC;
                """
            ).fetchall()

        chunks_by_file: dict[int, list[ChunkDetails]] = {}
        for r in chunk_rows:
            fid = int(r["file_id"])
            chunks_by_file.setdefault(fid, []).append(
                ChunkDetails(
                    chunk_id=int(r["chunk_id"]),
                    file_id=fid,
                    path=str(r["path"]),
                    filename=str(r["filename"]),
                    ext=str(r["ext"]),
                    page_or_section=str(r["page_or_section"]) if r["page_or_section"] else None,
                    text=str(r["text"]),
                    mtime_ns=int(r["mtime_ns"]),
                    size_bytes=int(r["size_bytes"]),
                )
            )

        return [
            (frec := self._row_to_file(frow), chunks_by_file.get(frec.id, []))
            for frow in file_rows
        ]

    def replace_virtual_topics(
        self,
        topics_data: Sequence[tuple[str, str, Sequence[str], Sequence[tuple[int, float]]]],
    ) -> list[TopicRecord]:
        """Atomically replace virtual topic collections and file-to-topic assignments.

        Each item in topics_data is:
          (topic_name, method, keywords, [(file_id, confidence), ...])
        """
        now = _utc_now()
        created: list[TopicRecord] = []

        with self.connect() as conn:
            conn.execute("UPDATE files SET topic_id = NULL;")
            conn.execute("DELETE FROM file_topics;")
            conn.execute("DELETE FROM topics;")

            for name, method, keywords, members in topics_data:
                kw_list = [str(k) for k in keywords]
                cur = conn.execute(
                    """
                    INSERT INTO topics (name, method, keywords_json, doc_count, created_at_utc)
                    VALUES (?, ?, ?, ?, ?);
                    """,
                    (name, method, json.dumps(kw_list), len(members), now),
                )
                topic_id = int(cur.lastrowid)
                for file_id, confidence in members:
                    conn.execute(
                        """
                        INSERT INTO file_topics (file_id, topic_id, confidence, assigned_at_utc)
                        VALUES (?, ?, ?, ?);
                        """,
                        (int(file_id), topic_id, float(confidence), now),
                    )
                    conn.execute(
                        "UPDATE files SET topic_id = ? WHERE id = ?;",
                        (topic_id, int(file_id)),
                    )
                created.append(
                    TopicRecord(
                        id=topic_id,
                        name=name,
                        method=method,
                        keywords=tuple(kw_list),
                        doc_count=len(members),
                        created_at_utc=now,
                    )
                )
        return created

    def list_virtual_topics(self) -> list[TopicRecord]:
        """Return all currently stored virtual topic collections."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM topics ORDER BY doc_count DESC, name ASC;"
            ).fetchall()
        return [
            TopicRecord(
                id=int(r["id"]),
                name=str(r["name"]),
                method=str(r["method"]),
                keywords=tuple(str(x) for x in json.loads(str(r["keywords_json"]))),
                doc_count=int(r["doc_count"]),
                created_at_utc=str(r["created_at_utc"]),
            )
            for r in rows
        ]

    def get_files_in_topic(self, topic_id: int) -> list[FileRecord]:
        """Return active indexed files belonging to a virtual topic collection."""
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT f.*
                FROM files AS f
                JOIN file_topics AS ft ON ft.file_id = f.id
                WHERE ft.topic_id = ? AND f.status = 'indexed'
                ORDER BY f.filename ASC;
                """,
                (topic_id,),
            ).fetchall()
            return [self._row_to_file(r) for r in rows]

    def list_unclustered_files(self) -> list[FileRecord]:
        """Return active indexed files not assigned to any virtual topic."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM files WHERE status = 'indexed' AND topic_id IS NULL ORDER BY filename ASC;"
            ).fetchall()
            return [self._row_to_file(r) for r in rows]
