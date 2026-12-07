import type {
  ChatResponse,
  CombineExecuteResponse,
  CombinePreviewResponse,
  DuplicateKeepStrategy,
  ExactDuplicatesResponse,
  FilePreviewOut,
  FsOperationResponse,
  HealthAuditResponse,
  HealthResponse,
  IndexingSettingsOut,
  IndexJobStateOut,
  OpenFileResponse,
  PermissionsResponse,
  ProfileReportOut,
  RemoveAllDuplicatesResponse,
  SearchResponse,
  TopicListResponse,
  WriteScopes,
} from "../types/api";

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const payload = (await res.json()) as { detail?: unknown };
      if (typeof payload.detail === "string") {
        detail = payload.detail;
      } else if (Array.isArray(payload.detail) && payload.detail.length > 0) {
        detail = payload.detail
          .map((item) => (item && typeof item === "object" && "msg" in item ? String(item.msg) : String(item)))
          .join("; ");
      }
    } catch {
      // Ignore non-JSON error body
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

export const api = {
  getHealth: () => requestJson<HealthResponse>("/api/health"),

  getHealthAudit: (limit = 50, includeDrift = false) =>
    requestJson<HealthAuditResponse>(
      `/api/health/audit?limit=${limit}${includeDrift ? "&include_drift=true" : ""}`,
    ),

  getRoots: () => requestJson<{ approved_roots: string[] }>("/api/config/roots"),

  addRoot: (path: string, persist = true) =>
    requestJson<{ approved_roots: string[] }>("/api/config/roots", {
      method: "POST",
      body: JSON.stringify({ path, persist }),
    }),

  removeRoot: (path: string, persist = true) =>
    requestJson<{ approved_roots: string[] }>(
      `/api/config/roots?path=${encodeURIComponent(path)}`,
      {
        method: "DELETE",
        body: JSON.stringify({ path, persist }),
      },
    ),

  getIndexingSettings: () => requestJson<IndexingSettingsOut>("/api/config/indexing"),

  updateIndexingSettings: (payload: {
    per_file_timeout_seconds?: number;
    max_data_blob_mb?: number;
  }) =>
    requestJson<IndexingSettingsOut>("/api/config/indexing", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  profileWorkspace: () =>
    requestJson<ProfileReportOut>("/api/indexing/profile", { method: "POST" }),

  startIndexing: (force_retry_failed = false) =>
    requestJson<IndexJobStateOut>("/api/indexing/start", {
      method: "POST",
      body: JSON.stringify({ force_retry_failed }),
    }),

  pauseIndexing: () => requestJson<IndexJobStateOut>("/api/indexing/pause", { method: "POST" }),

  resumeIndexing: () => requestJson<IndexJobStateOut>("/api/indexing/resume", { method: "POST" }),

  retryFailedIndexing: () =>
    requestJson<IndexJobStateOut>("/api/indexing/retry", { method: "POST" }),

  getIndexingStatus: () => requestJson<IndexJobStateOut>("/api/indexing/status"),

  toggleWatcher: (enabled: boolean) =>
    requestJson<{ watcher_running: boolean }>("/api/watcher/toggle", {
      method: "POST",
      body: JSON.stringify({ enabled }),
    }),

  search: (payload: {
    query: string;
    mode?: "hybrid" | "keyword" | "semantic";
    extensions?: string[] | null;
    use_reranker?: boolean;
    limit?: number;
    offset?: number;
    min_score?: number | null;
  }) =>
    requestJson<SearchResponse>("/api/search", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  chat: (message: string) =>
    requestJson<ChatResponse>("/api/chat", {
      method: "POST",
      body: JSON.stringify({ message }),
    }),

  confirmChat: (approve: boolean) =>
    requestJson<ChatResponse>("/api/chat/confirm", {
      method: "POST",
      body: JSON.stringify({ approve }),
    }),

  resetChat: () => requestJson<{ status: string }>("/api/chat/reset", { method: "POST" }),

  previewFile: (path: string, sectionLabel?: string | null, maxChars = 4000) => {
    const params = new URLSearchParams({ path, max_chars: String(maxChars) });
    if (sectionLabel) params.set("section_label", sectionLabel);
    return requestJson<FilePreviewOut>(`/api/files/preview?${params.toString()}`);
  },

  openFile: (path: string, section_label?: string | null) =>
    requestJson<OpenFileResponse>("/api/files/open", {
      method: "POST",
      body: JSON.stringify({ path, section_label: section_label ?? null }),
    }),

  getExactDuplicates: () => requestJson<ExactDuplicatesResponse>("/api/duplicates/exact"),

  removeAllDuplicates: (payload: {
    keep_strategy: DuplicateKeepStrategy;
    reason?: string;
    confirm: boolean;
  }) =>
    requestJson<RemoveAllDuplicatesResponse>("/api/duplicates/remove-all", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getTopics: () => requestJson<TopicListResponse>("/api/topics"),

  discoverTopics: (payload: {
    method?: "auto" | "hdbscan" | "kmeans" | "agglomerative";
    n_clusters?: number | null;
    use_llm_naming?: boolean;
  }) =>
    requestJson<TopicListResponse>("/api/topics/discover", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  previewCombineTopics: (payload: {
    file_ids: number[];
    destination_path: string;
    output_format: "md" | "docx" | "txt" | "pdf";
  }) =>
    requestJson<CombinePreviewResponse>("/api/topics/combine/preview", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  executeCombineTopics: (payload: {
    file_ids: number[];
    destination_path: string;
    output_format: "md" | "docx" | "txt" | "pdf";
    title: string;
    overwrite: boolean;
    confirm: boolean;
  }) =>
    requestJson<CombineExecuteResponse>("/api/topics/combine/execute", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getPermissions: () => requestJson<PermissionsResponse>("/api/permissions"),

  setPermissionsMode: (payload: {
    read_only: boolean;
    scopes: WriteScopes;
    confirm_write_activation: boolean;
  }) =>
    requestJson<PermissionsResponse>("/api/permissions/mode", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  executeFsOperation: (payload: {
    operation: "create_directory" | "copy_file" | "move_file" | "rename_file" | "safe_delete";
    source_path: string;
    destination_path?: string | null;
    reason?: string;
    confirm: boolean;
  }) =>
    requestJson<FsOperationResponse>("/api/fs/operation", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};
