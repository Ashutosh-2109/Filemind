"""System health, root configuration, permissions, audit log, and gated FS routes."""

from __future__ import annotations

import anyio
from fastapi import APIRouter, Depends, Query

from app.api.dependencies import get_runtime
from app.api.mappers import to_audit_out, to_scopes_out, to_stats_out
from app.api.schemas import (
    AuditListResponse,
    FlaggedFileOut,
    FsOperationRequest,
    FsOperationResponse,
    HealthAuditResponse,
    HealthResponse,
    PermissionsModeRequest,
    PermissionsResponse,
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
    runtime: FileMindRuntime = Depends(get_runtime),
) -> HealthAuditResponse:
    stats = runtime.get_stats()
    with runtime.store.connect() as conn:
        fts_count = int(conn.execute("SELECT COUNT(*) FROM chunks_fts;").fetchone()[0])

    expected_embedded = max(0, stats.total_chunks - stats.pending_embeddings)
    vec_count = runtime.vector_store.count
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
        for f in runtime.get_failed_files()
    ]
    return HealthAuditResponse(
        stats=to_stats_out(stats),
        vector_count=vec_count,
        fts_chunk_parity_ok=(fts_count == stats.total_chunks),
        vector_chunk_parity_ok=(vec_count == expected_embedded),
        flagged_files=flagged,
        recent_audit=[to_audit_out(e) for e in runtime.get_audit_entries(limit=limit)],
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
