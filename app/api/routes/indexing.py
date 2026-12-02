"""Indexing, dry-run profiling, live SSE progress, and Watchdog control endpoints."""

from __future__ import annotations

import json
from typing import AsyncIterator

import anyio
from fastapi import APIRouter, Depends, status
from fastapi.responses import StreamingResponse

from app.api.dependencies import get_runtime
from app.api.mappers import to_job_state_out
from app.api.schemas import (
    ExtensionStatsOut,
    IndexJobStateOut,
    IndexStartRequest,
    ProfileReportOut,
    WatcherToggleRequest,
    WatcherToggleResponse,
)
from app.indexing.profiler import format_profile_report
from app.services.runtime import FileMindRuntime

router = APIRouter(prefix="/api", tags=["indexing"])


@router.post("/indexing/profile", response_model=ProfileReportOut)
async def profile_roots(runtime: FileMindRuntime = Depends(get_runtime)) -> ProfileReportOut:
    report = await anyio.to_thread.run_sync(runtime.profile_workspace)
    return ProfileReportOut(
        roots=list(report.roots),
        total_dirs_scanned=report.total_dirs_scanned,
        total_dirs_blocked=report.total_dirs_blocked,
        total_files_seen=report.total_files_seen,
        total_bytes_seen=report.total_bytes_seen,
        supported_files=report.supported_files,
        supported_bytes=report.supported_bytes,
        unsupported_files=report.unsupported_files,
        unsupported_bytes=report.unsupported_bytes,
        oversized_supported_files=report.oversized_supported_files,
        cloud_placeholder_files=report.cloud_placeholder_files,
        estimated_chunks_conservative=report.estimated_chunks_conservative,
        estimated_vectors_f32_mb=report.estimated_vectors_f32_mb,
        estimated_vectors_f16_mb=report.estimated_vectors_f16_mb,
        supported_by_extension=[
            ExtensionStatsOut(ext=e.ext, count=e.count, total_bytes=e.total_bytes)
            for e in report.supported_by_extension
        ],
        unsupported_by_extension=[
            ExtensionStatsOut(ext=e.ext, count=e.count, total_bytes=e.total_bytes)
            for e in report.unsupported_by_extension
        ],
        formatted_summary=format_profile_report(report),
    )


@router.post(
    "/indexing/start",
    response_model=IndexJobStateOut,
    status_code=status.HTTP_202_ACCEPTED,
)
async def start_indexing(
    req: IndexStartRequest | None = None,
    runtime: FileMindRuntime = Depends(get_runtime),
) -> IndexJobStateOut:
    force_retry = req.force_retry_failed if req is not None else False
    snap = runtime.start_indexing(background=True, force_retry_failed=force_retry)
    return to_job_state_out(snap, runtime.get_stats())


@router.post("/indexing/pause", response_model=IndexJobStateOut)
async def pause_indexing(runtime: FileMindRuntime = Depends(get_runtime)) -> IndexJobStateOut:
    snap = runtime.pause_indexing()
    return to_job_state_out(snap, runtime.get_stats())


@router.post(
    "/indexing/resume",
    response_model=IndexJobStateOut,
    status_code=status.HTTP_202_ACCEPTED,
)
async def resume_indexing(runtime: FileMindRuntime = Depends(get_runtime)) -> IndexJobStateOut:
    snap = runtime.start_indexing(background=True, force_retry_failed=False)
    return to_job_state_out(snap, runtime.get_stats())


@router.post(
    "/indexing/retry",
    response_model=IndexJobStateOut,
    status_code=status.HTTP_202_ACCEPTED,
)
async def retry_failed_indexing(runtime: FileMindRuntime = Depends(get_runtime)) -> IndexJobStateOut:
    snap = runtime.start_indexing(background=True, force_retry_failed=True)
    return to_job_state_out(snap, runtime.get_stats())


@router.get("/indexing/status", response_model=IndexJobStateOut)
async def indexing_status(runtime: FileMindRuntime = Depends(get_runtime)) -> IndexJobStateOut:
    snap = runtime.get_index_snapshot()
    return to_job_state_out(snap, runtime.get_stats())


@router.get("/indexing/events")
async def indexing_events(runtime: FileMindRuntime = Depends(get_runtime)) -> StreamingResponse:
    """Server-Sent Events (SSE) stream reporting live background indexing state."""

    async def event_stream() -> AsyncIterator[str]:
        initial = to_job_state_out(runtime.get_index_snapshot(), runtime.get_stats())
        yield f"data: {json.dumps(initial.model_dump())}\n\n"
        while initial.running:
            next_snap = await anyio.to_thread.run_sync(runtime.wait_for_snapshot_change, 0.5)
            payload = to_job_state_out(next_snap, runtime.get_stats())
            yield f"data: {json.dumps(payload.model_dump())}\n\n"
            initial = payload

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post("/watcher/toggle", response_model=WatcherToggleResponse)
async def toggle_watcher(
    req: WatcherToggleRequest,
    runtime: FileMindRuntime = Depends(get_runtime),
) -> WatcherToggleResponse:
    running = await anyio.to_thread.run_sync(runtime.set_watcher_enabled, req.enabled)
    return WatcherToggleResponse(watcher_running=running)
