"""Read-only Folder Inventory Profiler for dry-run scale assessment before indexing.

Walks approved directories using stat() metadata ONLY (no file content reads,
no SHA-256 hashing, no embedding calls, and no cloud placeholder downloads).
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path

from app.core.config import IndexingConfig, load_config
from app.core.exclusions import check_size_exclusion, is_transient_temp_file
from app.core.path_guard import PathGuard, PathSecurityError
from app.document_processing.extractors import ExtractorRegistry
from app.indexing.win_attributes import is_cloud_placeholder


@dataclass(frozen=True)
class ExtensionStats:
    """File count and byte total for a single extension."""

    ext: str
    count: int
    total_bytes: int


@dataclass(frozen=True)
class LargestFileEntry:
    """Metadata for a large file surfaced during dry-run profiling."""

    path: str
    ext: str
    size_bytes: int
    supported: bool
    exceeds_cap: bool


@dataclass(frozen=True)
class FolderProfileReport:
    """Complete dry-run inventory summary across approved roots."""

    roots: tuple[str, ...]
    total_dirs_scanned: int
    total_dirs_blocked: int
    total_files_seen: int
    total_bytes_seen: int
    supported_files: int
    supported_bytes: int
    unsupported_files: int
    unsupported_bytes: int
    oversized_supported_files: int
    oversized_supported_bytes: int
    cloud_placeholder_files: int
    cloud_placeholder_bytes: int
    unreadable_entries: int
    supported_by_extension: list[ExtensionStats] = field(default_factory=list)
    unsupported_by_extension: list[ExtensionStats] = field(default_factory=list)
    largest_files: list[LargestFileEntry] = field(default_factory=list)
    estimated_chunks_conservative: int = 0
    estimated_vectors_f32_mb: float = 0.0
    estimated_vectors_f16_mb: float = 0.0


def _bytes_to_human(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:.2f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{num_bytes} B"


class FolderProfiler:
    """Runs stat-only dry-run inventories inside PathGuard bounds."""

    def __init__(
        self,
        path_guard: PathGuard,
        *,
        extractors: ExtractorRegistry | None = None,
        config: IndexingConfig | None = None,
    ) -> None:
        self.path_guard = path_guard
        self.extractors = extractors or ExtractorRegistry()
        self.config = config or IndexingConfig()

    def profile(
        self,
        *,
        embedding_dim: int = 384,
        top_n_extensions: int = 12,
        top_n_largest: int = 10,
    ) -> FolderProfileReport:
        """Scan approved roots via os.scandir stat() only without reading file contents."""
        max_bytes = self.config.max_file_size_mb * 1024 * 1024

        dirs_scanned = 0
        dirs_blocked = 0
        files_seen = 0
        bytes_seen = 0
        supported_files = 0
        supported_bytes = 0
        unsupported_files = 0
        unsupported_bytes = 0
        oversized_files = 0
        oversized_bytes = 0
        cloud_files = 0
        cloud_bytes = 0
        unreadable = 0

        sup_ext_map: dict[str, list[int]] = {}
        unsup_ext_map: dict[str, list[int]] = {}
        largest_candidates: list[LargestFileEntry] = []

        for root in self.path_guard.approved_roots:
            stack: list[Path] = [root]
            while stack:
                current = stack.pop()
                dirs_scanned += 1
                try:
                    with os.scandir(current) as it:
                        entries = sorted(it, key=lambda e: e.name.casefold())
                except OSError:
                    unreadable += 1
                    continue

                subdirs: list[Path] = []
                for entry in entries:
                    entry_path = Path(entry.path)
                    try:
                        is_dir = entry.is_dir(follow_symlinks=False)
                        is_file = entry.is_file(follow_symlinks=False)
                    except OSError:
                        unreadable += 1
                        continue

                    if is_dir:
                        try:
                            validated_dir = self.path_guard.validate_path(
                                entry_path, must_exist=True, allow_dir=True, allow_file=False
                            )
                            subdirs.append(validated_dir)
                        except PathSecurityError:
                            dirs_blocked += 1
                        continue

                    if not is_file or is_transient_temp_file(entry_path):
                        continue

                    try:
                        validated_file = self.path_guard.validate_path(
                            entry_path, must_exist=True, allow_dir=False, allow_file=True
                        )
                        st = entry.stat(follow_symlinks=False)
                    except (PathSecurityError, OSError):
                        unreadable += 1
                        continue

                    size = int(st.st_size)
                    ext = validated_file.suffix.casefold() or "<none>"
                    files_seen += 1
                    bytes_seen += size

                    if self.config.skip_cloud_placeholders and is_cloud_placeholder(validated_file):
                        cloud_files += 1
                        cloud_bytes += size
                        continue

                    is_supported = self.extractors.supports(validated_file)
                    exceeds = is_supported and (
                        check_size_exclusion(
                            validated_file,
                            size,
                            max_file_size_mb=self.config.max_file_size_mb,
                            max_data_blob_mb=self.config.max_data_blob_mb,
                            data_blob_extensions=self.config.data_blob_extensions,
                        )
                        is not None
                    )

                    largest_candidates.append(
                        LargestFileEntry(
                            path=str(validated_file),
                            ext=ext,
                            size_bytes=size,
                            supported=is_supported,
                            exceeds_cap=exceeds,
                        )
                    )
                    if len(largest_candidates) > top_n_largest * 4:
                        largest_candidates.sort(key=lambda x: x.size_bytes, reverse=True)
                        largest_candidates = largest_candidates[:top_n_largest]

                    if exceeds:
                        oversized_files += 1
                        oversized_bytes += size
                        continue

                    if is_supported:
                        supported_files += 1
                        supported_bytes += size
                        bucket = sup_ext_map.setdefault(ext, [0, 0])
                        bucket[0] += 1
                        bucket[1] += size
                    else:
                        unsupported_files += 1
                        unsupported_bytes += size
                        bucket = unsup_ext_map.setdefault(ext, [0, 0])
                        bucket[0] += 1
                        bucket[1] += size

                stack.extend(reversed(subdirs))

        sup_list = sorted(
            (ExtensionStats(ext=k, count=v[0], total_bytes=v[1]) for k, v in sup_ext_map.items()),
            key=lambda x: x.total_bytes,
            reverse=True,
        )[:top_n_extensions]
        unsup_list = sorted(
            (ExtensionStats(ext=k, count=v[0], total_bytes=v[1]) for k, v in unsup_ext_map.items()),
            key=lambda x: x.total_bytes,
            reverse=True,
        )[:top_n_extensions]
        largest_candidates.sort(key=lambda x: x.size_bytes, reverse=True)

        # Conservative footprint heuristic assuming ~1 chunk per 4 KB of indexable bytes.
        est_chunks = max(supported_files, supported_bytes // 4096) if supported_files else 0
        est_f32_mb = round((est_chunks * embedding_dim * 4) / (1024 * 1024), 2)
        est_f16_mb = round((est_chunks * embedding_dim * 2) / (1024 * 1024), 2)

        return FolderProfileReport(
            roots=tuple(str(r) for r in self.path_guard.approved_roots),
            total_dirs_scanned=dirs_scanned,
            total_dirs_blocked=dirs_blocked,
            total_files_seen=files_seen,
            total_bytes_seen=bytes_seen,
            supported_files=supported_files,
            supported_bytes=supported_bytes,
            unsupported_files=unsupported_files,
            unsupported_bytes=unsupported_bytes,
            oversized_supported_files=oversized_files,
            oversized_supported_bytes=oversized_bytes,
            cloud_placeholder_files=cloud_files,
            cloud_placeholder_bytes=cloud_bytes,
            unreadable_entries=unreadable,
            supported_by_extension=sup_list,
            unsupported_by_extension=unsup_list,
            largest_files=largest_candidates[:top_n_largest],
            estimated_chunks_conservative=est_chunks,
            estimated_vectors_f32_mb=est_f32_mb,
            estimated_vectors_f16_mb=est_f16_mb,
        )


def format_profile_report(report: FolderProfileReport) -> str:
    """Format a dry-run inventory report cleanly for terminal output."""
    lines = [
        "=== Filemind Dry-Run Folder Inventory ===",
        f"Roots: {', '.join(report.roots)}",
        f"Directories scanned: {report.total_dirs_scanned} (blocked/skipped: {report.total_dirs_blocked})",
        f"Total files seen: {report.total_files_seen:,} ({_bytes_to_human(report.total_bytes_seen)})",
        f"  • Indexable supported: {report.supported_files:,} ({_bytes_to_human(report.supported_bytes)})",
        f"  • Skipped unsupported: {report.unsupported_files:,} ({_bytes_to_human(report.unsupported_bytes)})",
        f"  • Skipped oversized:   {report.oversized_supported_files:,} ({_bytes_to_human(report.oversized_supported_bytes)})",
        f"  • Cloud placeholders:  {report.cloud_placeholder_files:,} ({_bytes_to_human(report.cloud_placeholder_bytes)})",
        f"Estimated vectors (heuristic): ~{report.estimated_chunks_conservative:,} chunks "
        f"(float32 ~{report.estimated_vectors_f32_mb} MB | float16 ~{report.estimated_vectors_f16_mb} MB)",
    ]
    if report.supported_by_extension:
        lines.append("\nTop Supported Extensions:")
        for item in report.supported_by_extension:
            lines.append(f"  {item.ext:10s} {item.count:6d} files  {_bytes_to_human(item.total_bytes)}")
    if report.unsupported_by_extension:
        lines.append("\nTop Skipped Unsupported Extensions:")
        for item in report.unsupported_by_extension:
            lines.append(f"  {item.ext:10s} {item.count:6d} files  {_bytes_to_human(item.total_bytes)}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Filemind read-only Folder Inventory Profiler.")
    parser.add_argument(
        "--root",
        action="append",
        dest="roots",
        required=True,
        help="Explicit folder path to profile (read-only stat scan; no content reads).",
    )
    parser.add_argument("--config", help="Optional YAML config path.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    guard = PathGuard(
        args.roots,
        blocked_dir_names=cfg.security.blocked_dir_names,
        blocked_open_extensions=cfg.security.blocked_open_extensions,
        allow_drive_roots=cfg.security.allow_drive_roots,
    )
    report = FolderProfiler(guard, config=cfg.indexing).profile(
        embedding_dim=cfg.retrieval.embedding_dim
    )
    print(format_profile_report(report))


if __name__ == "__main__":
    main()
