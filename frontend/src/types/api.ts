export type DashboardTab = "chat" | "duplicates" | "topics" | "health";

export interface WriteScopes {
  allow_create_dir: boolean;
  allow_copy: boolean;
  allow_move: boolean;
  allow_rename: boolean;
  allow_delete: boolean;
  allow_combine: boolean;
}

export interface IndexStatsOut {
  total_files: number;
  indexed_files: number;
  needs_ocr_files: number;
  failed_files: number;
  timed_out_files: number;
  skipped_files: number;
  deleted_files: number;
  total_chunks: number;
  pending_embeddings: number;
  pending_vector_deletes: number;
}

export interface HealthResponse {
  service: string;
  status: string;
  read_only: boolean;
  write_scopes: WriteScopes;
  approved_roots: string[];
  ollama_online: boolean;
  ollama_model: string;
  vector_count: number;
  vector_dtype: string;
  watcher_running: boolean;
  stats: IndexStatsOut;
}

export interface IndexingSettingsOut {
  per_file_timeout_seconds: number;
  max_data_blob_mb: number;
  max_file_size_mb: number;
  vector_dtype: string;
  default_top_k: number;
  min_semantic_score: number;
}

export interface IndexJobStateOut {
  running: boolean;
  status: string;
  stage: string;
  started_at_epoch: number | null;
  elapsed_seconds: number;
  files_total: number;
  files_scanned: number;
  files_remaining: number;
  progress_pct: number;
  files_indexed: number;
  files_skipped_unchanged: number;
  files_moved: number;
  files_deleted: number;
  files_failed: number;
  files_needs_ocr: number;
  files_timed_out: number;
  files_skipped_limit_or_cloud: number;
  current_path: string | null;
  vectors_added: number;
  vectors_removed: number;
  total_vectors: number;
  last_error: string | null;
  recent_logs: string[];
  indexed_files_list: string[];
  unchanged_files_list: string[];
  skipped_files_list: string[];
  failed_files_list: string[];
  timed_out_files_list: string[];
  remaining_files_list: string[];
  stats: IndexStatsOut;
}

export interface ExtensionStatsOut {
  ext: string;
  count: number;
  total_bytes: number;
}

export interface ProfileReportOut {
  roots: string[];
  total_dirs_scanned: number;
  total_dirs_blocked: number;
  total_files_seen: number;
  total_bytes_seen: number;
  supported_files: number;
  supported_bytes: number;
  unsupported_files: number;
  unsupported_bytes: number;
  oversized_supported_files: number;
  cloud_placeholder_files: number;
  estimated_chunks_conservative: number;
  estimated_vectors_f32_mb: number;
  estimated_vectors_f16_mb: number;
  supported_by_extension: ExtensionStatsOut[];
  unsupported_by_extension: ExtensionStatsOut[];
  formatted_summary: string;
}

export interface SearchHitOut {
  rank: number;
  file_id: number;
  chunk_id: number;
  path: string;
  filename: string;
  ext: string;
  page_or_section: string | null;
  snippet: string;
  score: number;
  rrf_score: number;
  fts_rank: number | null;
  fts_score: number | null;
  vector_rank: number | null;
  vector_score: number | null;
  rerank_score: number | null;
  size_bytes: number;
  mtime_ns: number;
  matched_sections: string[];
}

export interface SearchResponse {
  query: string;
  mode: string;
  total: number;
  limit: number;
  offset: number;
  results: SearchHitOut[];
}

export interface ResultRefOut {
  rank: number;
  file_id: number;
  path: string;
  filename: string;
  ext: string;
  page_or_section: string | null;
  snippet: string;
  score: number;
  size_bytes: number;
  mtime_ns: number;
  matched_sections: string[];
}

export interface FilePreviewOut {
  path: string;
  filename: string;
  section_label: string | null;
  content: string;
  truncated: boolean;
}

export interface PendingActionOut {
  operation: string;
  source_path: string;
  destination_path: string | null;
  reason: string;
  tool_source: string;
}

export interface ChatResponse {
  reply: string;
  intent: string;
  used_llm: boolean;
  results: ResultRefOut[];
  previews: FilePreviewOut[];
  pending_action: PendingActionOut | null;
}

export interface OpenFileResponse {
  opened: boolean;
  path: string;
  message: string;
  navigated_to_page: boolean;
}

export interface ExactDuplicateFileOut {
  file_id: number;
  filename: string;
  path: string;
  ext: string;
  size_bytes: number;
  mtime_ns: number;
  mtime_utc: string;
}

export interface ExactDuplicateGroupOut {
  sha256: string;
  file_size_bytes: number;
  reclaimable_bytes: number;
  files: ExactDuplicateFileOut[];
}

export interface ExactDuplicatesResponse {
  groups: ExactDuplicateGroupOut[];
  total_duplicate_files: number;
  total_reclaimable_bytes: number;
}

export type DuplicateKeepStrategy = "oldest" | "newest" | "shortest_path";

export interface RemoveAllDuplicateFailureOut {
  path: string;
  error: string;
}

export interface RemoveAllDuplicatesResponse {
  kept_paths: string[];
  removed_paths: string[];
  removed_count: number;
  reclaimed_bytes: number;
  failures: RemoveAllDuplicateFailureOut[];
}

export interface TopicFileOut {
  file_id: number;
  filename: string;
  path: string;
  ext: string;
  size_bytes: number;
  mtime_ns: number;
}

export interface TopicCollectionOut {
  topic_id: number;
  name: string;
  method: string;
  keywords: string[];
  doc_count: number;
  files: TopicFileOut[];
}

export interface TopicListResponse {
  method_used: string | null;
  used_llm_naming: boolean;
  collections: TopicCollectionOut[];
  unclustered_files: TopicFileOut[];
}

export interface CombinePreviewResponse {
  destination_path: string;
  output_format: string;
  destination_exists: boolean;
  source_files: Array<{
    file_id: number;
    filename: string;
    path: string;
    size_bytes: number;
  }>;
}

export interface CombineExecuteResponse {
  destination_path: string;
  output_format: string;
  files_combined: number;
  bytes_written: number;
}

export interface FlaggedFileOut {
  file_id: number;
  filename: string;
  path: string;
  ext: string;
  status: string;
  retry_count: number;
  error_message: string | null;
}

export interface AuditEntryOut {
  id: number;
  timestamp_utc: string;
  actor: string;
  operation: string;
  source_path: string;
  destination_path: string | null;
  approval_status: string;
  outcome: string;
  details: Record<string, unknown>;
}

export interface ResourceTelemetryOut {
  cpu_percent?: number | null;
  ram_used_mb?: number | null;
  ram_total_mb?: number | null;
  ram_percent?: number | null;
  process_rss_mb?: number | null;
  gpu_available?: boolean;
  gpu_name?: string | null;
  vram_allocated_mb?: number | null;
  vram_reserved_mb?: number | null;
  vram_total_mb?: number | null;
  sqlite_db_bytes?: number;
  vector_store_bytes?: number;
  total_index_storage_bytes?: number;
}

export interface DriftAuditOut {
  missing_files?: string[];
  changed_files?: string[];
  unindexed_files?: string[];
  unsupported_files?: string[];
  sqlite_integrity_ok?: boolean;
  fts_integrity_ok?: boolean;
}

export interface HealthAuditResponse {
  stats: IndexStatsOut;
  vector_count: number;
  fts_chunk_parity_ok: boolean;
  vector_chunk_parity_ok: boolean;
  flagged_files: FlaggedFileOut[];
  recent_audit: AuditEntryOut[];
  resources?: ResourceTelemetryOut | null;
  drift?: DriftAuditOut | null;
}

export interface PermissionsResponse {
  read_only: boolean;
  scopes: WriteScopes;
  note: string;
}

export interface FsOperationResponse {
  operation: string;
  source_path: string;
  destination_path: string | null;
  status: string;
}
