"""Shared noise, temp-lockfile, and oversized data-blob exclusion helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

DEFAULT_DATA_BLOB_EXTENSIONS: tuple[str, ...] = (".csv", ".tsv", ".html", ".htm")
TRANSIENT_TEMP_SUFFIXES: tuple[str, ...] = (
    ".tmp",
    ".crdownload",
    ".part",
    ".swp",
    ".swo",
)


def is_transient_temp_file(path: Path) -> bool:
    """Return True for Office lockfiles (~$...) and transient download/editor temp files."""
    name = path.name
    if not name:
        return True
    lower = name.casefold()
    if lower.startswith("~$") or lower.startswith(".~lock."):
        return True
    return lower.endswith(TRANSIENT_TEMP_SUFFIXES)


def check_size_exclusion(
    path: Path,
    size_bytes: int,
    *,
    max_file_size_mb: int,
    max_data_blob_mb: int = 2,
    data_blob_extensions: Iterable[str] = DEFAULT_DATA_BLOB_EXTENSIONS,
) -> str | None:
    """Return an exclusion reason if file exceeds data-blob or general size limits."""
    ext = path.suffix.casefold()
    blob_exts = {e.casefold() if e.startswith(".") else f".{e.casefold()}" for e in data_blob_extensions}
    if max_data_blob_mb > 0 and ext in blob_exts:
        cap = max_data_blob_mb * 1024 * 1024
        if size_bytes > cap:
            return f"Raw data/HTML file exceeds max_data_blob_mb ({max_data_blob_mb} MB)."
    general_cap = max_file_size_mb * 1024 * 1024
    if max_file_size_mb > 0 and size_bytes > general_cap:
        return f"File exceeds max_file_size_mb ({max_file_size_mb} MB)."
    return None
