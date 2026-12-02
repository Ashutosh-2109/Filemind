"""Deterministic path validation and Windows symlink/junction escape defense.

Security invariant: Never treat an LLM prompt or tool description as a security
boundary. Every filesystem read, index, open, or mutation must pass PathGuard.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Iterable, Sequence

# Case-insensitive folder names blocked inside approved roots and inside root ancestry.
DEFAULT_BLOCKED_DIR_NAMES: frozenset[str] = frozenset(
    {
        "$recycle.bin",
        "system volume information",
        "windows",
        "program files",
        "program files (x86)",
        "programdata",
        "appdata",
        ".git",
        ".venv",
        "venv",
        "node_modules",
        ".next",
        "dist",
        "build",
        ".turbo",
        "coverage",
        "__pycache__",
        ".ssh",
        ".gnupg",
    }
)

# Extensions that must never be launched via OS default shell open.
DEFAULT_BLOCKED_OPEN_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".exe",
        ".bat",
        ".cmd",
        ".ps1",
        ".vbs",
        ".vbe",
        ".js",
        ".jse",
        ".wsf",
        ".wsh",
        ".msi",
        ".msp",
        ".scr",
        ".com",
        ".pif",
        ".lnk",
        ".hta",
        ".cpl",
    }
)


class PathSecurityError(PermissionError):
    """Raised when a path escapes approved roots or violates safety policy."""


def _is_windows_reparse_point(path: Path) -> bool:
    """Detect Windows symlinks and NTFS directory junctions reliably."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    file_attrs = getattr(st, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    return bool(file_attrs & reparse_flag)


def _reject_unsafe_raw_syntax(raw_str: str) -> None:
    """Reject empty inputs, null bytes, UNC network shares, and device namespaces."""
    if not raw_str or not raw_str.strip():
        raise PathSecurityError("Path cannot be empty.")
    if "\x00" in raw_str:
        raise PathSecurityError("Path contains null byte.")
    normalized_slashes = raw_str.replace("/", "\\")
    if normalized_slashes.startswith("\\\\"):
        raise PathSecurityError(
            f"UNC network paths and Windows device namespaces are blocked: {raw_str!r}"
        )


def _is_drive_or_fs_root(resolved: Path) -> bool:
    """Return True for paths like 'C:\\' or '/' that expose an entire drive."""
    return resolved == Path(resolved.anchor) or len(resolved.parts) <= 1


class PathGuard:
    """Validates filesystem paths against explicitly user-approved root directories."""

    def __init__(
        self,
        approved_roots: Sequence[str | Path],
        *,
        blocked_dir_names: Iterable[str] = DEFAULT_BLOCKED_DIR_NAMES,
        blocked_open_extensions: Iterable[str] = DEFAULT_BLOCKED_OPEN_EXTENSIONS,
        allow_drive_roots: bool = False,
    ) -> None:
        self._blocked_dirs = frozenset(name.casefold() for name in blocked_dir_names)
        self._blocked_open_exts = frozenset(ext.casefold() for ext in blocked_open_extensions)
        self._allow_drive_roots = allow_drive_roots
        self._roots: tuple[Path, ...] = self._validate_and_normalize_roots(approved_roots)

    @property
    def approved_roots(self) -> tuple[Path, ...]:
        """Return canonical resolved Path objects for all approved roots."""
        return self._roots

    def _validate_and_normalize_roots(
        self, approved_roots: Sequence[str | Path]
    ) -> tuple[Path, ...]:
        normalized: list[Path] = []
        seen: set[str] = set()
        for raw_root in approved_roots:
            raw_str = str(raw_root)
            _reject_unsafe_raw_syntax(raw_str)
            candidate = Path(raw_str).expanduser()
            if not candidate.is_absolute():
                raise PathSecurityError(f"Approved root must be an absolute path: {raw_root!r}")
            try:
                resolved = candidate.resolve(strict=True)
            except OSError as exc:
                raise PathSecurityError(
                    f"Approved root does not exist or cannot be accessed: {raw_root!r}"
                ) from exc

            if not resolved.is_dir():
                raise PathSecurityError(f"Approved root is not a directory: {resolved}")
            if not self._allow_drive_roots and _is_drive_or_fs_root(resolved):
                raise PathSecurityError(
                    f"Exposing an entire drive or filesystem root is disallowed: {resolved}"
                )

            # Block roots located inside sensitive OS/user folders (e.g., Windows, AppData, .ssh).
            for part in resolved.parts[1:]:
                if part.casefold() in self._blocked_dirs:
                    raise PathSecurityError(
                        f"Approved root contains protected directory segment {part!r}: {resolved}"
                    )

            dedup_key = os.path.normcase(str(resolved))
            if dedup_key not in seen:
                seen.add(dedup_key)
                normalized.append(resolved)
        return tuple(normalized)

    def _find_matching_root(self, resolved_path: Path) -> Path | None:
        for root in self._roots:
            if resolved_path.is_relative_to(root):
                return root
        return None

    def _check_ancestry_reparse_points(self, candidate: Path, matched_root: Path) -> None:
        """Inspect existing path components inside root for symlinks/NTFS junctions.

        Even after Path.resolve(), checking intermediate reparse points blocks
        unexpected link traversal into unapproved targets when combined with strict
        target verification.
        """
        current = candidate
        # Walk upward from candidate toward filesystem root until we leave existing entries
        # or reach matched_root. Any existing reparse point must still resolve within root.
        while True:
            if os.path.lexists(current) and _is_windows_reparse_point(current):
                try:
                    link_target = current.resolve(strict=True)
                except OSError as exc:
                    raise PathSecurityError(
                        f"Broken or unreadable symlink/junction encountered: {current}"
                    ) from exc
                if self._find_matching_root(link_target) is None:
                    raise PathSecurityError(
                        f"Symlink/junction escape blocked: {current} -> {link_target}"
                    )
            if current == matched_root or current.parent == current:
                break
            current = current.parent

    def validate_path(
        self,
        candidate: str | Path,
        *,
        must_exist: bool = False,
        allow_dir: bool = True,
        allow_file: bool = True,
        allow_root_itself: bool = True,
    ) -> Path:
        """Validate a path against approved roots, blocked segments, and link escapes.

        Returns the canonical resolved Path if safe, or raises PathSecurityError.
        """
        if not self._roots:
            raise PathSecurityError("No approved directories are configured.")

        raw_str = str(candidate)
        _reject_unsafe_raw_syntax(raw_str)

        raw_path = Path(raw_str).expanduser()
        if not raw_path.is_absolute():
            raise PathSecurityError(f"Path must be absolute: {raw_str!r}")

        try:
            resolved = raw_path.resolve(strict=must_exist)
        except OSError as exc:
            raise PathSecurityError(f"Cannot resolve target path {raw_str!r}: {exc}") from exc

        matched_root = self._find_matching_root(resolved)
        if matched_root is None:
            raise PathSecurityError(
                f"Access denied — path is outside approved roots: {resolved}"
            )

        if not allow_root_itself and resolved == matched_root:
            raise PathSecurityError(
                f"Operation is not permitted directly on an approved root directory: {resolved}"
            )

        # Check every relative directory/file segment under matched_root against blocked dirs.
        rel_parts = resolved.relative_to(matched_root).parts
        for idx, part in enumerate(rel_parts):
            is_last = idx == len(rel_parts) - 1
            # Block if this segment is a blocked directory name (or any non-leaf segment).
            if part.casefold() in self._blocked_dirs:
                if not is_last or resolved.is_dir() or not os.path.lexists(resolved):
                    raise PathSecurityError(
                        f"Access denied — protected directory segment {part!r}: {resolved}"
                    )

        # Verify raw un-resolved path segments didn't hop through an out-of-root junction/symlink.
        self._check_ancestry_reparse_points(raw_path, matched_root)

        if os.path.lexists(resolved):
            if resolved.is_dir() and not allow_dir:
                raise PathSecurityError(f"Expected a file, but path is a directory: {resolved}")
            if resolved.is_file() and not allow_file:
                raise PathSecurityError(f"Expected a directory, but path is a file: {resolved}")

        return resolved

    def validate_open_target(self, candidate: str | Path) -> Path:
        """Validate a file before launching it via OS default application."""
        resolved = self.validate_path(
            candidate,
            must_exist=True,
            allow_dir=False,
            allow_file=True,
            allow_root_itself=False,
        )
        if not resolved.is_file():
            raise PathSecurityError(f"Cannot open non-regular file: {resolved}")
        if resolved.suffix.casefold() in self._blocked_open_exts:
            raise PathSecurityError(
                f"Opening executable or script files is forbidden by security policy: {resolved.name}"
            )
        return resolved

    def is_allowed(self, candidate: str | Path) -> bool:
        """Non-throwing convenience check for filtering directory walks."""
        try:
            self.validate_path(candidate, must_exist=False)
            return True
        except PathSecurityError:
            return False
