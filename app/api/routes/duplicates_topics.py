"""Exact Duplicate Detection (SHA-256 only) and Topic Organization / Combination endpoints."""

from __future__ import annotations

import anyio
from fastapi import APIRouter, Depends

from app.api.dependencies import get_runtime
from app.api.mappers import format_mtime_utc, to_topic_file_out
from app.api.schemas import (
    CombineExecuteRequest,
    CombineExecuteResponse,
    CombinePreviewRequest,
    CombinePreviewResponse,
    ExactDuplicateFileOut,
    ExactDuplicateGroupOut,
    ExactDuplicatesResponse,
    RemoveAllDuplicatesRequest,
    RemoveAllDuplicatesResponse,
    TopicCollectionOut,
    TopicDiscoverRequest,
    TopicListResponse,
)
from app.services.runtime import FileMindRuntime

router = APIRouter(prefix="/api", tags=["duplicates_topics"])


@router.get("/duplicates/exact", response_model=ExactDuplicatesResponse)
async def get_exact_duplicates(
    runtime: FileMindRuntime = Depends(get_runtime),
) -> ExactDuplicatesResponse:
    report = await anyio.to_thread.run_sync(runtime.get_exact_duplicates)
    return ExactDuplicatesResponse(
        groups=[
            ExactDuplicateGroupOut(
                sha256=g.sha256,
                file_size_bytes=g.file_size_bytes,
                reclaimable_bytes=g.reclaimable_bytes,
                files=[
                    ExactDuplicateFileOut(
                        file_id=f.id,
                        filename=f.filename,
                        path=f.path,
                        ext=f.ext,
                        size_bytes=f.size_bytes,
                        mtime_ns=f.mtime_ns,
                        mtime_utc=format_mtime_utc(f.mtime_ns),
                    )
                    for f in g.files
                ],
            )
            for g in report.groups
        ],
        total_duplicate_files=report.total_duplicate_files,
        total_reclaimable_bytes=report.total_reclaimable_bytes,
    )


@router.post("/duplicates/remove-all", response_model=RemoveAllDuplicatesResponse)
async def remove_all_exact_duplicates(
    req: RemoveAllDuplicatesRequest,
    runtime: FileMindRuntime = Depends(get_runtime),
) -> RemoveAllDuplicatesResponse:
    result = await anyio.to_thread.run_sync(
        lambda: runtime.remove_all_exact_duplicates(
            keep_strategy=req.keep_strategy,
            reason=req.reason,
            confirm=req.confirm,
        )
    )
    return RemoveAllDuplicatesResponse(**result)


@router.post("/topics/discover", response_model=TopicListResponse)
async def discover_topics(
    req: TopicDiscoverRequest | None = None,
    runtime: FileMindRuntime = Depends(get_runtime),
) -> TopicListResponse:
    params = req or TopicDiscoverRequest()
    report = await anyio.to_thread.run_sync(
        lambda: runtime.discover_topics(
            method=params.method,
            n_clusters=params.n_clusters,
            use_llm_naming=params.use_llm_naming,
        )
    )
    return TopicListResponse(
        method_used=report.method_used,
        used_llm_naming=report.used_llm_naming,
        collections=[
            TopicCollectionOut(
                topic_id=col.topic.id,
                name=col.topic.name,
                method=col.topic.method,
                keywords=list(col.topic.keywords),
                doc_count=col.topic.doc_count,
                files=[to_topic_file_out(f) for f in col.files],
            )
            for col in report.collections
        ],
        unclustered_files=[to_topic_file_out(f) for f in report.unclustered_files],
    )


@router.get("/topics", response_model=TopicListResponse)
async def list_topics(runtime: FileMindRuntime = Depends(get_runtime)) -> TopicListResponse:
    stored = runtime.store.list_virtual_topics()
    collections = [
        TopicCollectionOut(
            topic_id=t.id,
            name=t.name,
            method=t.method,
            keywords=list(t.keywords),
            doc_count=t.doc_count,
            files=[to_topic_file_out(f) for f in runtime.store.get_files_in_topic(t.id)],
        )
        for t in stored
    ]
    unclustered = [to_topic_file_out(f) for f in runtime.store.list_unclustered_files()]
    return TopicListResponse(
        method_used=stored[0].method if stored else None,
        used_llm_naming=False,
        collections=collections,
        unclustered_files=unclustered,
    )


@router.post("/topics/combine/preview", response_model=CombinePreviewResponse)
async def preview_combine(
    req: CombinePreviewRequest,
    runtime: FileMindRuntime = Depends(get_runtime),
) -> CombinePreviewResponse:
    manifest = await anyio.to_thread.run_sync(
        lambda: runtime.preview_combine_documents(
            file_ids=req.file_ids,
            destination_path=req.destination_path,
            output_format=req.output_format,
        )
    )
    return CombinePreviewResponse(**manifest)


@router.post("/topics/combine/execute", response_model=CombineExecuteResponse)
async def execute_combine(
    req: CombineExecuteRequest,
    runtime: FileMindRuntime = Depends(get_runtime),
) -> CombineExecuteResponse:
    result = await anyio.to_thread.run_sync(
        lambda: runtime.execute_combine_documents(
            file_ids=req.file_ids,
            destination_path=req.destination_path,
            output_format=req.output_format,
            title=req.title,
            overwrite=req.overwrite,
            confirm=req.confirm,
        )
    )
    return CombineExecuteResponse(**result)
