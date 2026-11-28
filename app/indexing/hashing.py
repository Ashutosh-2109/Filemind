"""Streaming SHA-256 content hashing with constant memory overhead."""

from __future__ import annotations

import hashlib
from pathlib import Path


def compute_sha256(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 digest without loading the whole file into memory."""
    with path.open("rb") as handle:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(handle, "sha256").hexdigest()
        digest = hashlib.sha256()
        while block := handle.read(chunk_size):
            digest.update(block)
        return digest.hexdigest()
