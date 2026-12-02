"""Search, conversational chat, document preview, and OS file opening endpoints."""

from __future__ import annotations

import anyio
from fastapi import APIRouter, Depends, Query

from app.api.dependencies import get_runtime
from app.api.mappers import to_chat_response
from app.api.schemas import (
    ChatConfirmRequest,
    ChatRequest,
    ChatResponse,
    FilePreviewOut,
    OpenFileRequest,
    OpenFileResponse,
    SearchHitOut,
    SearchRequest,
    SearchResponse,
)
from app.services.runtime import FileMindRuntime

router = APIRouter(prefix="/api", tags=["search_chat"])


@router.post("/search", response_model=SearchResponse)
async def search_files(
    req: SearchRequest,
    runtime: FileMindRuntime = Depends(get_runtime),
) -> SearchResponse:
    hits, total = await anyio.to_thread.run_sync(
        lambda: runtime.search(
            req.query,
            mode=req.mode,
            extensions=req.extensions,
            use_reranker=req.use_reranker,
            limit=req.limit,
            offset=req.offset,
            min_score=req.min_score,
        )
    )
    items = [
        SearchHitOut(
            rank=req.offset + idx,
            file_id=h.file_id,
            chunk_id=h.chunk_id,
            path=h.path,
            filename=h.filename,
            ext=h.ext,
            page_or_section=h.page_or_section,
            snippet=h.snippet,
            score=h.score,
            rrf_score=h.rrf_score,
            fts_rank=h.fts_rank,
            fts_score=h.fts_score,
            vector_rank=h.vector_rank,
            vector_score=h.vector_score,
            rerank_score=h.rerank_score,
            size_bytes=h.size_bytes,
            mtime_ns=h.mtime_ns,
            matched_sections=list(h.matched_sections),
        )
        for idx, h in enumerate(hits, start=1)
    ]
    return SearchResponse(
        query=req.query,
        mode=req.mode,
        total=total,
        limit=req.limit,
        offset=req.offset,
        results=items,
    )


@router.post("/chat", response_model=ChatResponse)
async def chat_query(
    req: ChatRequest,
    runtime: FileMindRuntime = Depends(get_runtime),
) -> ChatResponse:
    resp = await runtime.chat_async(req.message)
    return to_chat_response(resp)


@router.post("/chat/confirm", response_model=ChatResponse)
async def chat_confirm(
    req: ChatConfirmRequest,
    runtime: FileMindRuntime = Depends(get_runtime),
) -> ChatResponse:
    resp = await runtime.confirm_chat_action_async(approve=req.approve)
    return to_chat_response(resp)


@router.post("/chat/reset")
async def reset_chat(runtime: FileMindRuntime = Depends(get_runtime)) -> dict[str, str]:
    await anyio.to_thread.run_sync(runtime.reset_chat)
    return {"status": "ok"}


@router.get("/files/preview", response_model=FilePreviewOut)
async def preview_file(
    path: str = Query(min_length=1),
    section_label: str | None = Query(default=None),
    max_chars: int = Query(default=2000, ge=100, le=20000),
    runtime: FileMindRuntime = Depends(get_runtime),
) -> FilePreviewOut:
    prev = await anyio.to_thread.run_sync(
        lambda: runtime.preview_document(path, section_label=section_label, max_chars=max_chars)
    )
    return FilePreviewOut(
        path=str(prev.path),
        filename=prev.filename,
        section_label=prev.section_label,
        content=prev.content,
        truncated=prev.truncated,
    )


@router.post("/files/open", response_model=OpenFileResponse)
async def open_file(
    req: OpenFileRequest,
    runtime: FileMindRuntime = Depends(get_runtime),
) -> OpenFileResponse:
    res = await anyio.to_thread.run_sync(
        lambda: runtime.open_document(req.path, section_label=req.section_label)
    )
    return OpenFileResponse(
        opened=res.opened,
        path=str(res.path),
        message=res.message,
        navigated_to_page=res.navigated_to_page,
    )
