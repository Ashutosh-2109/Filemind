"""Non-destructive index health, filesystem drift, and resource telemetry checks."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import sqlite3

import psutil

from app.core.config import FilemindConfig
from app.core.exclusions import check_size_exclusion, is_transient_temp_file
from app.core.path_guard import PathGuard, PathSecurityError
from app.document_processing.extractors import ExtractorRegistry
from app.indexing.store import FileRecord, IndexStats, IndexStore, normalize_win_path
from app.retrieval.vector_store import VectorStore


@dataclass(frozen=True)
class ResourceTelemetry:
    """Host CPU/RAM, CUDA GPU/VRAM, and index storage footprint."""

    cpu_percent: float
    ram_used_mb: float
    ram_total_mb: float
    ram_percent: float
    process_rss_mb: float
    gpu_available: bool
    gpu_name: str | None
    vram_allocated_mb: float | None
    vram_reserved_mb: float | None
    vram_total_mb: float | None
    sqlite_db_bytes: int
    vector_store_bytes: int
    total_index_storage_bytes: int


@dataclass(frozen=True)
class DriftAuditReport:
    """Non-destructive comparison between SQLite index records and approved disk roots."""

    missing_files: list[str] = field(default_factory=list)
    changed_files: list[str] = field(default_factory=list)
    unindexed_files: list[str] = field(default_factory=list)
    unsupported_files: list[str] = field(default_factory=list)
    sqlite_integrity_ok: bool = True
    fts_integrity_ok: bool = True


@dataclass(frozen=True)
class FullHealthAudit:
    """Consolidated index, filesystem drift, resource telemetry, and flagged-file audit."""

    stats: IndexStats
    vector_count: int
    fts_chunk_parity_ok: bool
    vector_chunk_parity_ok: bool
    flagged_files: list[FileRecord]
    resources: ResourceTelemetry
    drift: DriftAuditReport | None


def _dir_size_bytes(directory: Path) -> int:
    if not directory.exists():
        return 0
    total = 0
    for root, _dirs, files in os.walk(directory):
        for fname in files:
            try:
                total += (Path(root) / fname).stat().st_size
            except OSError:
                continue
    return total


def _sqlite_storage_bytes(db_path: Path) -> int:
    total = 0
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(f"{db_path}{suffix}")
        try:
            if candidate.is_file():
                total += candidate.stat().st_size
        except OSError:
            continue
    return total


def collect_resource_telemetry(cfg: FilemindConfig) -> ResourceTelemetry:
    """Gather local CPU, RAM, CUDA VRAM, and SQLite/vector disk footprints safely."""
    vm = psutil.virtual_memory()
    cpu_pct = float(psutil.cpu_percent(interval=0.05))
    proc_rss_mb = float(psutil.Process().memory_info().rss) / (1024 * 1024)

    gpu_available = False
    gpu_name: str | None = None
    vram_alloc_mb: float | None = None
    vram_res_mb: float | None = None
    vram_total_mb: float | None = None

    try:
        import torch

        if torch.cuda.is_available():
            gpu_available = True
            idx = torch.cuda.current_device()
            gpu_name = str(torch.cuda.get_device_name(idx))
            vram_alloc_mb = round(torch.cuda.memory_allocated(idx) / (1024 * 1024), 2)
            vram_res_mb = round(torch.cuda.memory_reserved(idx) / (1024 * 1024), 2)
            _free_b, total_b = torch.cuda.mem_get_info(idx)
            vram_total_mb = round(total_b / (1024 * 1024), 2)
    except Exception:
        # Leave GPU metrics gracefully disabled if CUDA runtime unavailable.
        pass

    db_path = cfg.resolve_storage_path(cfg.storage.database_path)
    vec_dir = cfg.resolve_storage_path(cfg.storage.vector_store_dir)
    db_bytes = _sqlite_storage_bytes(db_path)
    vec_bytes = _dir_size_bytes(vec_dir)

    return ResourceTelemetry(
        cpu_percent=round(cpu_pct, 1),
        ram_used_mb=round(vm.used / (1024 * 1024), 1),
        ram_total_mb=round(vm.total / (1024 * 1024), 1),
        ram_percent=round(float(vm.percent), 1),
        process_rss_mb=round(proc_rss_mb, 1),
        gpu_available=gpu_available,
        gpu_name=gpu_name,
        vram_allocated_mb=vram_alloc_mb,
        vram_reserved_mb=vram_res_mb,
        vram_total_mb=vram_total_mb,
        sqlite_db_bytes=db_bytes,
        vector_store_bytes=vec_bytes,
        total_index_storage_bytes=db_bytes + vec_bytes,
    )


def _check_sqlite_and_fts(store: IndexStore) -> tuple[int, bool, bool]:
    with store.connect() as conn:
        fts_count = int(conn.execute("SELECT COUNT(*) FROM chunks_fts;").fetchone()[0])
        sqlite_ok = False
        try:
            row = conn.execute("PRAGMA quick_check;").fetchone()
            sqlite_ok = bool(row and str(row[0]).casefold() == "ok")
        except sqlite3.Error:
            sqlite_ok = False

        fts_ok = False
        try:
            conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('integrity-check');")
            fts_ok = True
        except sqlite3.Error:
            fts_ok = False
    return fts_count, sqlite_ok, fts_ok


def _scan_filesystem_drift(
    store: IndexStore,
    path_guard: PathGuard,
    extractors: ExtractorRegistry,
    cfg: FilemindConfig,
    *,
    sqlite_ok: bool,
    fts_ok: bool,
    max_entries: int = 200,
) -> DriftAuditReport:
    missing: list[str] = []
    changed: list[str] = []
    unindexed: list[str] = []
    unsupported_exts: list[str] = []
    seen_unsupported_exts: set[str] = set()

    tracked_records: dict[str, FileRecord] = {}
    for root in path_guard.approved_roots:
        root_id = store.get_root_id(root) if hasattr(store, "get_root_id") else None
        if root_id is None:
            continue
        for rec in store.list_active_files_under_root(root_id):
            tracked_records[rec.norm_path] = rec
            p = Path(rec.path)
            if not p.exists():
                if len(missing) < max_entries:
                    missing.append(rec.path)
                continue
            if rec.status == "indexed":
                try:
                    st = p.stat()
                    if int(st.st_size) != rec.size_bytes or int(st.st_mtime_ns) != rec.mtime_ns:
                        if len(changed) < max_entries:
                            changed.append(rec.path)
                except OSError:
                    if len(missing) < max_entries:
                        missing.append(rec.path)

    # Non-destructive walk of approved directories to find unindexed supported files & unsupported types.
    for root in path_guard.approved_roots:
        stack: list[Path] = [root]
        while stack:
            current = stack.pop()
            try:
                with os.scandir(current) as it:
                    entries = sorted(it, key=lambda e: e.name.casefold())
            except OSError:
                continue

            subdirs: list[Path] = []
            for entry in entries:
                entry_path = Path(entry.path)
                try:
                    is_dir = entry.is_dir(follow_symlinks=False)
                    is_file = entry.is_file(follow_symlinks=False)
                except OSError:
                    continue

                if is_dir:
                    try:
                        subdirs.append(
                            path_guard.validate_path(
                                entry_path, must_exist=True, allow_dir=True, allow_file=False
                            )
                        )
                    except PathSecurityError:
                        continue
                elif is_file:
                    if is_transient_temp_file(entry_path):
                        continue
                    try:
                        validated = path_guard.validate_path(
                            entry_path, must_exist=True, allow_dir=False, allow_file=True
                        )
                    except PathSecurityError:
                        continue

                    if not extractors.supports(validated):
                        ext = validated.suffix.casefold() or "<none>"
                        if ext not in seen_unsupported_exts:
                            seen_unsupported_exts.add(ext)
                            unsupported_exts.append(ext)
                        continue

                    try:
                        size_bytes = int(validated.stat().st_size)
                    except OSError:
                        continue
                    if (
                        check_size_exclusion(
                            validated,
                            size_bytes,
                            max_file_size_mb=cfg.indexing.max_file_size_mb,
                            max_data_blob_mb=cfg.indexing.max_data_blob_mb,
                            data_blob_extensions=cfg.indexing.data_blob_extensions,
                        )
                        is not None
                    ):
                        continue

                    norm = normalize_win_path(validated)
                    if norm not in tracked_records and len(unindexed) < max_entries:
                        unindexed.append(str(validated))
            stack.extend(reversed(subdirs))

    return DriftAuditReport(
        missing_files=missing,
        changed_files=changed,
        unindexed_files=unindexed,
        unsupported_files=sorted(unsupported_exts),
        sqlite_integrity_ok=sqlite_ok,
        fts_integrity_ok=fts_ok,
    )


def run_health_audit(
    store: IndexStore,
    vector_store: VectorStore,
    path_guard: PathGuard,
    extractors: ExtractorRegistry,
    cfg: FilemindConfig,
    *,
    include_drift: bool = True,
) -> FullHealthAudit:
    """Execute read-only index parity, filesystem drift, and resource audit."""
    stats = store.get_stats()
    fts_count, sqlite_ok, fts_ok = _check_sqlite_and_fts(store)
    expected_embedded = max(0, stats.total_chunks - stats.pending_embeddings)
    vec_count = vector_store.count
    flagged = store.get_failed_files()
    resources = collect_resource_telemetry(cfg)
    drift = (
        _scan_filesystem_drift(
            store,
            path_guard,
            extractors,
            cfg,
            sqlite_ok=sqlite_ok,
            fts_ok=fts_ok,
        )
        if include_drift
        else None
    )
    return FullHealthAudit(
        stats=stats,
        vector_count=vec_count,
        fts_chunk_parity_ok=(fts_count == stats.total_chunks),
        vector_chunk_parity_ok=(vec_count == expected_embedded),
        flagged_files=flagged,
        resources=resources,
        drift=drift,
    )
