"""Pydantic v2 request and response schemas for the FileMind FastAPI backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class WriteScopesSchema(BaseModel):
    allow_create_dir: bool = False
    allow_copy: bool = False
    allow_move: bool = False
    allow_rename: bool = False
    allow_delete: bool = False
    allow_combine: bool = False


class PermissionsResponse(BaseModel):
    read_only: bool
    scopes: WriteScopesSchema
    note: str


class PermissionsModeRequest(BaseModel):
    read_only: bool
    confirm_write_activation: bool = False
    scopes: WriteScopesSchema = Field(default_factory=WriteScopesSchema)


class RootAddRequest(BaseModel):
    path: str = Field(min_length=1)
    persist: bool = True


class RootRemoveRequest(BaseModel):
    path: str = Field(min_length=1)
    persist: bool = True


class RootsResponse(BaseModel):
    approved_roots: list[str]


class IndexStatsOut(BaseModel):
    total_files: int
    indexed_files: int
    needs_ocr_files: int
    failed_files: int
    timed_out_files: int = 0
    skipped_files: int
    deleted_files: int
    total_chunks: int
    pending_embeddings: int
    pending_vector_deletes: int


class HealthResponse(BaseModel):
    service: str = "FileMind API"
    status: str = "ok"
    read_only: bool
    write_scopes: WriteScopesSchema
    approved_roots: list[str]
    ollama_online: bool
    ollama_model: str
    vector_count: int
    vector_dtype: str
    watcher_running: bool
    stats: IndexStatsOut


class AuditEntryOut(BaseModel):
    id: int
    timestamp_utc: str
    actor: str
    operation: str
    source_path: str
    destination_path: str | None = None
    approval_status: str
    outcome: str
    details: dict[str, object] = Field(default_factory=dict)


class AuditListResponse(BaseModel):
    entries: list[AuditEntryOut]


class FlaggedFileOut(BaseModel):
    file_id: int
    filename: str
    path: str
    ext: str
    status: str
    retry_count: int
    error_message: str | None = None


class ResourceTelemetryOut(BaseModel):
    cpu_percent: float | None = None
    ram_used_mb: float | None = None
    ram_total_mb: float | None = None
    ram_percent: float | None = None
    process_rss_mb: float | None = None
    gpu_available: bool = False
    gpu_name: str | None = None
    vram_allocated_mb: float | None = None
    vram_reserved_mb: float | None = None
    vram_total_mb: float | None = None
    sqlite_db_bytes: int = 0
    vector_store_bytes: int = 0
    total_index_storage_bytes: int = 0


class DriftAuditOut(BaseModel):
    missing_files: list[str] = Field(default_factory=list)
    changed_files: list[str] = Field(default_factory=list)
    unindexed_files: list[str] = Field(default_factory=list)
    unsupported_files: list[str] = Field(default_factory=list)
    sqlite_integrity_ok: bool = True
    fts_integrity_ok: bool = True


class HealthAuditResponse(BaseModel):
    stats: IndexStatsOut
    vector_count: int
    fts_chunk_parity_ok: bool
    vector_chunk_parity_ok: bool
    flagged_files: list[FlaggedFileOut]
    recent_audit: list[AuditEntryOut]
    resources: ResourceTelemetryOut | None = None
    drift: DriftAuditOut | None = None


class ExtensionStatsOut(BaseModel):
    ext: str
    count: int
    total_bytes: int


class ProfileReportOut(BaseModel):
    roots: list[str]
    total_dirs_scanned: int
    total_dirs_blocked: int
    total_files_seen: int
    total_bytes_seen: int
    supported_files: int
    supported_bytes: int
    unsupported_files: int
    unsupported_bytes: int
    oversized_supported_files: int
    cloud_placeholder_files: int
    estimated_chunks_conservative: int
    estimated_vectors_f32_mb: float
    estimated_vectors_f16_mb: float
    supported_by_extension: list[ExtensionStatsOut]
    unsupported_by_extension: list[ExtensionStatsOut]
    formatted_summary: str


class IndexStartRequest(BaseModel):
    force_retry_failed: bool = False


class IndexJobStateOut(BaseModel):
    running: bool
    status: str
    stage: str
    started_at_epoch: float | None = None
    elapsed_seconds: float
    files_total: int
    files_scanned: int
    files_remaining: int = 0
    progress_pct: float = 0.0
    files_indexed: int
    files_skipped_unchanged: int
    files_moved: int
    files_deleted: int
    files_failed: int
    files_needs_ocr: int
    files_timed_out: int
    files_skipped_limit_or_cloud: int = 0
    current_path: str | None = None
    vectors_added: int
    vectors_removed: int
    total_vectors: int
    last_error: str | None = None
    recent_logs: list[str]
    indexed_files_list: list[str] = Field(default_factory=list)
    unchanged_files_list: list[str] = Field(default_factory=list)
    skipped_files_list: list[str] = Field(default_factory=list)
    failed_files_list: list[str] = Field(default_factory=list)
    timed_out_files_list: list[str] = Field(default_factory=list)
    remaining_files_list: list[str] = Field(default_factory=list)
    stats: IndexStatsOut


class IndexingSettingsOut(BaseModel):
    per_file_timeout_seconds: float
    max_data_blob_mb: int
    max_file_size_mb: int
    vector_dtype: str
    default_top_k: int
    min_semantic_score: float


class IndexingSettingsUpdateRequest(BaseModel):
    per_file_timeout_seconds: float | None = Field(default=None, ge=0.0, le=600.0)
    max_data_blob_mb: int | None = Field(default=None, ge=0, le=100)


class WatcherToggleRequest(BaseModel):
    enabled: bool


class WatcherToggleResponse(BaseModel):
    watcher_running: bool


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    mode: Literal["hybrid", "keyword", "semantic"] = "hybrid"
    extensions: list[str] | None = None
    use_reranker: bool = False
    limit: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)


class SearchHitOut(BaseModel):
    rank: int
    file_id: int
    chunk_id: int
    path: str
    filename: str
    ext: str
    page_or_section: str | None = None
    snippet: str
    score: float
    rrf_score: float
    fts_rank: int | None = None
    fts_score: float | None = None
    vector_rank: int | None = None
    vector_score: float | None = None
    rerank_score: float | None = None
    size_bytes: int
    mtime_ns: int
    matched_sections: list[str] = Field(default_factory=list)


class SearchResponse(BaseModel):
    query: str
    mode: str
    total: int
    limit: int
    offset: int
    results: list[SearchHitOut]


class ResultRefOut(BaseModel):
    rank: int
    file_id: int
    path: str
    filename: str
    ext: str
    page_or_section: str | None = None
    snippet: str
    score: float
    size_bytes: int
    mtime_ns: int
    matched_sections: list[str] = Field(default_factory=list)


class FilePreviewOut(BaseModel):
    path: str
    filename: str
    section_label: str | None = None
    content: str
    truncated: bool


class PendingActionOut(BaseModel):
    operation: str
    source_path: str
    destination_path: str | None = None
    reason: str
    tool_source: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)


class ChatConfirmRequest(BaseModel):
    approve: bool


class ChatResponse(BaseModel):
    reply: str
    intent: str
    used_llm: bool
    results: list[ResultRefOut]
    previews: list[FilePreviewOut]
    pending_action: PendingActionOut | None = None


class OpenFileRequest(BaseModel):
    path: str = Field(min_length=1)
    section_label: str | None = None


class OpenFileResponse(BaseModel):
    opened: bool
    path: str
    message: str
    navigated_to_page: bool


class ExactDuplicateFileOut(BaseModel):
    file_id: int
    filename: str
    path: str
    ext: str
    size_bytes: int
    mtime_ns: int
    mtime_utc: str


class ExactDuplicateGroupOut(BaseModel):
    sha256: str
    file_size_bytes: int
    reclaimable_bytes: int
    files: list[ExactDuplicateFileOut]


class ExactDuplicatesResponse(BaseModel):
    groups: list[ExactDuplicateGroupOut]
    total_duplicate_files: int
    total_reclaimable_bytes: int


class RemoveAllDuplicatesRequest(BaseModel):
    keep_strategy: Literal["oldest", "newest", "shortest_path"] = "oldest"
    reason: str = (
        "User explicitly confirmed moving all redundant exact SHA-256 duplicates to Recycle Bin."
    )
    confirm: bool = False


class RemoveAllDuplicateFailureOut(BaseModel):
    path: str
    error: str


class RemoveAllDuplicatesResponse(BaseModel):
    kept_paths: list[str]
    removed_paths: list[str]
    removed_count: int
    reclaimed_bytes: int
    failures: list[RemoveAllDuplicateFailureOut] = Field(default_factory=list)


class TopicDiscoverRequest(BaseModel):
    method: Literal["auto", "hdbscan", "kmeans", "agglomerative"] = "auto"
    n_clusters: int | None = Field(default=None, ge=2, le=50)
    use_llm_naming: bool = True


class TopicFileOut(BaseModel):
    file_id: int
    filename: str
    path: str
    ext: str
    size_bytes: int
    mtime_ns: int


class TopicCollectionOut(BaseModel):
    topic_id: int
    name: str
    method: str
    keywords: list[str]
    doc_count: int
    files: list[TopicFileOut]


class TopicListResponse(BaseModel):
    method_used: str | None = None
    used_llm_naming: bool = False
    collections: list[TopicCollectionOut]
    unclustered_files: list[TopicFileOut]


class CombinePreviewRequest(BaseModel):
    file_ids: list[int] = Field(min_length=1)
    destination_path: str = Field(min_length=1)
    output_format: Literal["md", "docx", "txt", "pdf"] = "md"


class CombineSourceFileOut(BaseModel):
    file_id: int
    filename: str
    path: str
    size_bytes: int


class CombinePreviewResponse(BaseModel):
    destination_path: str
    output_format: str
    destination_exists: bool
    source_files: list[CombineSourceFileOut]


class CombineExecuteRequest(CombinePreviewRequest):
    title: str = "Combined Topic Notes"
    overwrite: bool = False
    confirm: bool = False


class CombineExecuteResponse(BaseModel):
    destination_path: str
    output_format: str
    files_combined: int
    bytes_written: int


class FsOperationRequest(BaseModel):
    operation: Literal["create_directory", "copy_file", "move_file", "rename_file", "safe_delete"]
    source_path: str = Field(min_length=1)
    destination_path: str | None = None
    reason: str = ""
    confirm: bool = False


class FsOperationResponse(BaseModel):
    operation: str
    source_path: str
    destination_path: str | None = None
    status: str = "completed"
