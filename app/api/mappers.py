"""Shared domain-to-Pydantic mappers for FileMind FastAPI routes."""

from __future__ import annotations

from datetime import datetime, timezone

from app.agent.orchestrator import AgentResponse
from app.api.schemas import (
    AuditEntryOut,
    ChatResponse,
    FilePreviewOut,
    IndexJobStateOut,
    IndexStatsOut,
    PendingActionOut,
    ResultRefOut,
    TopicFileOut,
    WriteScopesSchema,
)
from app.core.approval import WriteScopes
from app.core.audit_log import AuditEntry
from app.indexing.store import FileRecord, IndexStats
from app.services.runtime import IndexJobState


def to_stats_out(stats: IndexStats) -> IndexStatsOut:
    return IndexStatsOut(
        total_files=stats.total_files,
        indexed_files=stats.indexed_files,
        needs_ocr_files=stats.needs_ocr_files,
        failed_files=stats.failed_files,
        timed_out_files=stats.timed_out_files,
        skipped_files=stats.skipped_files,
        deleted_files=stats.deleted_files,
        total_chunks=stats.total_chunks,
        pending_embeddings=stats.pending_embeddings,
        pending_vector_deletes=stats.pending_vector_deletes,
    )


def to_job_state_out(state: IndexJobState, stats: IndexStats) -> IndexJobStateOut:
    remaining = max(0, state.files_total - state.files_scanned) if state.files_total > 0 else 0
    if state.files_total > 0:
        progress_pct = round(min(100.0, (state.files_scanned / state.files_total) * 100.0), 1)
    elif not state.running and state.status == "completed":
        progress_pct = 100.0
    else:
        progress_pct = 0.0

    return IndexJobStateOut(
        running=state.running,
        status=state.status,
        stage=state.stage,
        started_at_epoch=state.started_at_epoch,
        elapsed_seconds=state.elapsed_seconds,
        files_total=state.files_total,
        files_scanned=state.files_scanned,
        files_remaining=remaining,
        progress_pct=progress_pct,
        files_indexed=state.files_indexed,
        files_skipped_unchanged=state.files_skipped_unchanged,
        files_moved=state.files_moved,
        files_deleted=state.files_deleted,
        files_failed=state.files_failed,
        files_needs_ocr=state.files_needs_ocr,
        files_timed_out=state.files_timed_out,
        files_skipped_limit_or_cloud=state.files_skipped_limit_or_cloud,
        current_path=state.current_path,
        vectors_added=state.vectors_added,
        vectors_removed=state.vectors_removed,
        total_vectors=state.total_vectors,
        last_error=state.last_error,
        recent_logs=list(state.recent_logs),
        indexed_files_list=list(state.indexed_files_list),
        unchanged_files_list=list(state.unchanged_files_list),
        skipped_files_list=list(state.skipped_files_list),
        failed_files_list=list(state.failed_files_list),
        timed_out_files_list=list(state.timed_out_files_list),
        remaining_files_list=list(state.remaining_files_list),
        stats=to_stats_out(stats),
    )


def to_scopes_out(scopes: WriteScopes) -> WriteScopesSchema:
    return WriteScopesSchema(
        allow_create_dir=scopes.create_dir,
        allow_copy=scopes.copy,
        allow_move=scopes.move,
        allow_rename=scopes.rename,
        allow_delete=scopes.delete,
        allow_combine=scopes.combine,
    )


def to_audit_out(entry: AuditEntry) -> AuditEntryOut:
    return AuditEntryOut(
        id=entry.id,
        timestamp_utc=entry.timestamp_utc,
        actor=entry.actor,
        operation=entry.operation,
        source_path=entry.source_path,
        destination_path=entry.destination_path,
        approval_status=entry.approval_status,
        outcome=entry.outcome,
        details=dict(entry.details),
    )


def to_topic_file_out(rec: FileRecord) -> TopicFileOut:
    return TopicFileOut(
        file_id=rec.id,
        filename=rec.filename,
        path=rec.path,
        ext=rec.ext,
        size_bytes=rec.size_bytes,
        mtime_ns=rec.mtime_ns,
    )


def format_mtime_utc(mtime_ns: int) -> str:
    return datetime.fromtimestamp(mtime_ns / 1e9, tz=timezone.utc).isoformat()


def to_chat_response(resp: AgentResponse) -> ChatResponse:
    pending = None
    if resp.pending_action is not None:
        pending = PendingActionOut(
            operation=resp.pending_action.operation,
            source_path=resp.pending_action.source_path,
            destination_path=resp.pending_action.destination_path,
            reason=resp.pending_action.reason,
            tool_source=resp.pending_action.tool_source,
        )
    return ChatResponse(
        reply=resp.reply,
        intent=resp.intent,
        used_llm=resp.used_llm,
        results=[
            ResultRefOut(
                rank=r.rank,
                file_id=r.file_id,
                path=r.path,
                filename=r.filename,
                ext=r.ext,
                page_or_section=r.page_or_section,
                snippet=r.snippet,
                score=r.score,
                size_bytes=r.size_bytes,
                mtime_ns=r.mtime_ns,
                matched_sections=list(r.matched_sections),
            )
            for r in resp.results
        ],
        previews=[
            FilePreviewOut(
                path=str(p.path),
                filename=p.filename,
                section_label=p.section_label,
                content=p.content,
                truncated=p.truncated,
            )
            for p in resp.previews
        ],
        pending_action=pending,
    )
