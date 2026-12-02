"""System health, root configuration, permissions, audit log, and gated FS routes."""

from __future__ import annotations

import anyio
from fastapi import APIRouter, Depends, Query

from app.api.dependencies import get_runtime
from app.api.mappers import to_audit_out, to_scopes_out, to_stats_out
from app.api.schemas import (
    AuditListResponse,
    DriftAuditOut,
    FlaggedFileOut,
    FsOperationRequest,
    FsOperationResponse,
    HealthAuditResponse,
    HealthResponse,
    IndexingSettingsOut,
    IndexingSettingsUpdateRequest,
    PermissionsModeRequest,
    PermissionsResponse,
    ResourceTelemetryOut,
    RootAddRequest,
    RootRemoveRequest,
    RootsResponse,
)
from app.core.approval import WriteScopes
from app.services.runtime import FileMindRuntime

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health", response_model=HealthResponse)
async def health_check(runtime: FileMindRuntime = Depends(get_runtime)) -> HealthResponse:
    ollama_ok = await anyio.to_thread.run_sync(runtime.llm_client.is_available)
    stats = runtime.get_stats()
    return HealthResponse(
        read_only=runtime.approval_gate.read_only,
        write_scopes=to_scopes_out(runtime.write_scopes),
        approved_roots=[str(r) for r in runtime.approved_roots],
        ollama_online=bool(ollama_ok),
        ollama_model=runtime.cfg.llm.model,
        vector_count=runtime.vector_store.count,
        vector_dtype=runtime.cfg.retrieval.vector_dtype,
        watcher_running=bool(runtime.watcher and runtime.watcher.is_running),
        stats=to_stats_out(stats),
    )


@router.get("/health/audit", response_model=HealthAuditResponse)
async def health_audit(
    limit: int = Query(default=50, ge=1, le=200),
    include_drift: bool = Query(default=True),
    runtime: FileMindRuntime = Depends(get_runtime),
) -> HealthAuditResponse:
    audit = await anyio.to_thread.run_sync(
        lambda: runtime.get_health_audit(include_drift=include_drift)
    )
    flagged = [
        FlaggedFileOut(
            file_id=f.id,
            filename=f.filename,
            path=f.path,
            ext=f.ext,
            status=f.status,
            retry_count=f.retry_count,
            error_message=f.error_message,
        )
        for f in audit.flagged_files
    ]
    r = audit.resources
    d = audit.drift
    return HealthAuditResponse(
        stats=to_stats_out(audit.stats),
        vector_count=audit.vector_count,
        fts_chunk_parity_ok=audit.fts_chunk_parity_ok,
        vector_chunk_parity_ok=audit.vector_chunk_parity_ok,
        flagged_files=flagged,
        recent_audit=[to_audit_out(e) for e in runtime.get_audit_entries(limit=limit)],
        resources=ResourceTelemetryOut(
            cpu_percent=r.cpu_percent,
            ram_used_mb=r.ram_used_mb,
            ram_total_mb=r.ram_total_mb,
            ram_percent=r.ram_percent,
            process_rss_mb=r.process_rss_mb,
            gpu_available=r.gpu_available,
            gpu_name=r.gpu_name,
            vram_allocated_mb=r.vram_allocated_mb,
            vram_reserved_mb=r.vram_reserved_mb,
            vram_total_mb=r.vram_total_mb,
            sqlite_db_bytes=r.sqlite_db_bytes,
            vector_store_bytes=r.vector_store_bytes,
            total_index_storage_bytes=r.total_index_storage_bytes,
        ),
        drift=(
            DriftAuditOut(
                missing_files=d.missing_files,
                changed_files=d.changed_files,
                unindexed_files=d.unindexed_files,
                unsupported_files=d.unsupported_files,
                sqlite_integrity_ok=d.sqlite_integrity_ok,
                fts_integrity_ok=d.fts_integrity_ok,
            )
            if d is not None
            else None
        ),
    )


@router.get("/config/roots", response_model=RootsResponse)
async def list_roots(runtime: FileMindRuntime = Depends(get_runtime)) -> RootsResponse:
    return RootsResponse(approved_roots=[str(r) for r in runtime.approved_roots])


@router.post("/config/roots", response_model=RootsResponse)
async def add_root(
    req: RootAddRequest,
    runtime: FileMindRuntime = Depends(get_runtime),
) -> RootsResponse:
    current = [str(r) for r in runtime.approved_roots]
    updated = list(dict.fromkeys([*current, req.path.strip()]))
    roots = await anyio.to_thread.run_sync(
        lambda: runtime.configure_roots(updated, persist=req.persist)
    )
    return RootsResponse(approved_roots=[str(r) for r in roots])


@router.delete("/config/roots", response_model=RootsResponse)
async def remove_root(
    path: str | None = Query(default=None),
    req: RootRemoveRequest | None = None,
    runtime: FileMindRuntime = Depends(get_runtime),
) -> RootsResponse:
    target = path or (req.path if req is not None else "")
    if not target.strip():
        raise ValueError("Provide a folder path via query '?path=' or JSON body.")
    persist = req.persist if req is not None else True
    norm_target = target.strip().casefold()
    updated = [str(r) for r in runtime.approved_roots if str(r).casefold() != norm_target]
    roots = await anyio.to_thread.run_sync(
        lambda: runtime.configure_roots(updated, persist=persist)
    )
    return RootsResponse(approved_roots=[str(r) for r in roots])


@router.get("/config/indexing", response_model=IndexingSettingsOut)
async def get_indexing_settings(
    runtime: FileMindRuntime = Depends(get_runtime),
) -> IndexingSettingsOut:
    return IndexingSettingsOut(
        per_file_timeout_seconds=runtime.cfg.indexing.per_file_timeout_seconds,
        max_data_blob_mb=runtime.cfg.indexing.max_data_blob_mb,
        max_file_size_mb=runtime.cfg.indexing.max_file_size_mb,
        vector_dtype=runtime.cfg.retrieval.vector_dtype,
        default_top_k=runtime.cfg.retrieval.default_top_k,
        min_semantic_score=runtime.cfg.retrieval.min_semantic_score,
    )


@router.post("/config/indexing", response_model=IndexingSettingsOut)
async def update_indexing_settings(
    req: IndexingSettingsUpdateRequest,
    runtime: FileMindRuntime = Depends(get_runtime),
) -> IndexingSettingsOut:
    idx = await anyio.to_thread.run_sync(
        lambda: runtime.update_indexing_config(
            per_file_timeout_seconds=req.per_file_timeout_seconds,
            max_data_blob_mb=req.max_data_blob_mb,
        )
    )
    return IndexingSettingsOut(
        per_file_timeout_seconds=idx.per_file_timeout_seconds,
        max_data_blob_mb=idx.max_data_blob_mb,
        max_file_size_mb=idx.max_file_size_mb,
        vector_dtype=runtime.cfg.retrieval.vector_dtype,
        default_top_k=runtime.cfg.retrieval.default_top_k,
        min_semantic_score=runtime.cfg.retrieval.min_semantic_score,
    )


@router.get("/permissions", response_model=PermissionsResponse)
async def get_permissions(runtime: FileMindRuntime = Depends(get_runtime)) -> PermissionsResponse:
    ro = runtime.approval_gate.read_only
    note = (
        "Read-Only mode active: all writes, moves, renames, copies, and deletions are blocked."
        if ro
        else "Session Write Mode active: only explicitly enabled scopes are permitted with confirmation."
    )
    return PermissionsResponse(
        read_only=ro,
        scopes=to_scopes_out(runtime.write_scopes),
        note=note,
    )


@router.post("/permissions/mode", response_model=PermissionsResponse)
async def set_permissions_mode(
    req: PermissionsModeRequest,
    runtime: FileMindRuntime = Depends(get_runtime),
) -> PermissionsResponse:
    scopes = WriteScopes(
        create_dir=req.scopes.allow_create_dir,
        copy=req.scopes.allow_copy,
        move=req.scopes.allow_move,
        rename=req.scopes.allow_rename,
        delete=req.scopes.allow_delete,
        combine=req.scopes.allow_combine,
    )
    ro, active_scopes = runtime.set_permissions(
        read_only=req.read_only,
        scopes=scopes,
        confirm_write_activation=req.confirm_write_activation,
    )
    note = (
        "Read-Only mode active."
        if ro
        else "Session Write Mode enabled (never persisted across server restarts)."
    )
    return PermissionsResponse(read_only=ro, scopes=to_scopes_out(active_scopes), note=note)


@router.get("/audit", response_model=AuditListResponse)
async def list_audit_log(
    limit: int = Query(default=50, ge=1, le=500),
    runtime: FileMindRuntime = Depends(get_runtime),
) -> AuditListResponse:
    entries = [to_audit_out(e) for e in runtime.get_audit_entries(limit=limit)]
    return AuditListResponse(entries=entries)


@router.post("/fs/operation", response_model=FsOperationResponse)
async def run_fs_operation(
    req: FsOperationRequest,
    runtime: FileMindRuntime = Depends(get_runtime),
) -> FsOperationResponse:
    res = await runtime.execute_fs_operation_async(
        operation=req.operation,
        source_path=req.source_path,
        destination_path=req.destination_path,
        reason=req.reason,
        confirm=req.confirm,
    )
    return FsOperationResponse(**res)
