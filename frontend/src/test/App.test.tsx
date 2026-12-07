import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function buildFetchMock(overrides?: { readOnly?: boolean; allowDelete?: boolean; allowCombine?: boolean }) {
  const ro = overrides?.readOnly ?? true;
  const allowDelete = overrides?.allowDelete ?? false;
  const allowCombine = overrides?.allowCombine ?? false;

  return vi.fn(async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const url = typeof input === "string" ? input : input.toString();
    const method = (init?.method ?? "GET").toUpperCase();

    if (url === "/api/health") {
      return jsonResponse({
        service: "FileMind API",
        status: "ok",
        read_only: ro,
        write_scopes: {
          allow_create_dir: false,
          allow_copy: false,
          allow_move: false,
          allow_rename: false,
          allow_delete: allowDelete,
          allow_combine: allowCombine,
        },
        approved_roots: ["C:\\Notes"],
        ollama_online: true,
        ollama_model: "qwen2.5:7b",
        vector_count: 14,
        vector_dtype: "float32",
        watcher_running: false,
        stats: {
          total_files: 6,
          indexed_files: 5,
          needs_ocr_files: 0,
          failed_files: 0,
          timed_out_files: 1,
          skipped_files: 0,
          deleted_files: 0,
          total_chunks: 14,
          pending_embeddings: 0,
          pending_vector_deletes: 0,
        },
      });
    }

    if (url === "/api/indexing/status") {
      return jsonResponse({
        running: false,
        status: "completed",
        stage: "completed",
        started_at_epoch: 1700000000,
        elapsed_seconds: 3.4,
        files_total: 6,
        files_scanned: 6,
        files_remaining: 0,
        progress_pct: 100.0,
        files_indexed: 5,
        files_skipped_unchanged: 0,
        files_moved: 0,
        files_deleted: 0,
        files_failed: 0,
        files_needs_ocr: 0,
        files_timed_out: 1,
        files_skipped_limit_or_cloud: 0,
        current_path: "C:\\Notes\\rag.pdf",
        vectors_added: 14,
        vectors_removed: 0,
        total_vectors: 14,
        last_error: null,
        recent_logs: ["[12:00:00] Discovered 6 files", "[12:00:03] Timed out: slow.pdf"],
        indexed_files_list: ["C:\\Notes\\rag.pdf", "C:\\Notes\\ml_intro.md"],
        unchanged_files_list: ["C:\\Notes\\old_unchanged.md"],
        skipped_files_list: [],
        failed_files_list: [],
        timed_out_files_list: ["C:\\Notes\\slow.pdf (timeout)"],
        remaining_files_list: [],
        stats: {
          total_files: 6,
          indexed_files: 5,
          needs_ocr_files: 0,
          failed_files: 0,
          timed_out_files: 1,
          skipped_files: 0,
          deleted_files: 0,
          total_chunks: 14,
          pending_embeddings: 0,
          pending_vector_deletes: 0,
        },
      });
    }

    if (url === "/api/config/indexing" && method === "GET") {
      return jsonResponse({
        per_file_timeout_seconds: 30,
        max_data_blob_mb: 2,
        max_file_size_mb: 100,
        vector_dtype: "float32",
        default_top_k: 20,
        min_semantic_score: 0.46,
      });
    }

    if (url === "/api/config/indexing" && method === "POST") {
      const payload = JSON.parse(String(init?.body ?? "{}")) as {
        per_file_timeout_seconds?: number;
        max_data_blob_mb?: number;
      };
      return jsonResponse({
        per_file_timeout_seconds: payload.per_file_timeout_seconds ?? 30,
        max_data_blob_mb: payload.max_data_blob_mb ?? 2,
        max_file_size_mb: 100,
        vector_dtype: "float32",
        default_top_k: 20,
        min_semantic_score: 0.46,
      });
    }

    if (url === "/api/chat" && method === "POST") {
      return jsonResponse({
        reply: "Found 1 matching document about RAG pipelines.",
        intent: "search",
        used_llm: true,
        results: [
          {
            rank: 1,
            file_id: 101,
            path: "C:\\Notes\\rag_notes.pdf",
            filename: "rag_notes.pdf",
            ext: ".pdf",
            page_or_section: "Page 3",
            snippet: "Hybrid BM25 plus dense BGE vector retrieval with RRF fusion.",
            score: 0.0328,
            size_bytes: 4096,
            mtime_ns: 1700000000000000000,
            matched_sections: ["Page 3", "Page 4"],
          },
        ],
        previews: [],
        pending_action: null,
      });
    }

    if (url.startsWith("/api/files/preview")) {
      return jsonResponse({
        path: "C:\\Notes\\rag_notes.pdf",
        filename: "rag_notes.pdf",
        section_label: "Page 3",
        content: "Detailed RAG excerpt from page 3.",
        truncated: false,
      });
    }

    if (url === "/api/files/open" && method === "POST") {
      return jsonResponse({
        opened: true,
        path: "C:\\Notes\\rag_notes.pdf",
        message: "Opened rag_notes.pdf in default OS application (section navigation not supported by OS launcher).",
        navigated_to_page: false,
      });
    }

    if (url === "/api/search" && method === "POST") {
      return jsonResponse({
        query: "rag",
        mode: "hybrid",
        total: 1,
        limit: 20,
        offset: 0,
        results: [
          {
            rank: 1,
            file_id: 101,
            chunk_id: 201,
            path: "C:\\Notes\\rag_notes.pdf",
            filename: "rag_notes.pdf",
            ext: ".pdf",
            page_or_section: "Page 3",
            snippet: "Hybrid search snippet.",
            score: 0.0328,
            rrf_score: 0.0328,
            fts_rank: 1,
            fts_score: -1.5,
            vector_rank: 1,
            vector_score: 0.88,
            rerank_score: null,
            size_bytes: 4096,
            mtime_ns: 1700000000000000000,
            matched_sections: ["Page 3"],
          },
        ],
      });
    }

    if (url === "/api/fs/operation" && method === "POST") {
      return jsonResponse({
        operation: "safe_delete",
        source_path: "C:\\Notes\\backup\\ml_notes_copy.md",
        destination_path: null,
        status: "completed",
      });
    }

    if (url === "/api/duplicates/remove-all" && method === "POST") {
      return jsonResponse({
        kept_paths: ["C:\\Notes\\ml_notes.md"],
        removed_paths: ["C:\\Notes\\backup\\ml_notes_copy.md"],
        removed_count: 1,
        reclaimed_bytes: 2048,
        failures: [],
      });
    }

    if (url === "/api/duplicates/exact") {
      return jsonResponse({
        groups: [
          {
            sha256: "abc123def456",
            file_size_bytes: 2048,
            reclaimable_bytes: 2048,
            files: [
              {
                file_id: 1,
                filename: "ml_notes.md",
                path: "C:\\Notes\\ml_notes.md",
                ext: ".md",
                size_bytes: 2048,
                mtime_ns: 1700000000000000000,
                mtime_utc: "2026-12-01T10:00:00+00:00",
              },
              {
                file_id: 2,
                filename: "ml_notes_copy.md",
                path: "C:\\Notes\\backup\\ml_notes_copy.md",
                ext: ".md",
                size_bytes: 2048,
                mtime_ns: 1700000001000000000,
                mtime_utc: "2026-12-01T11:00:00+00:00",
              },
            ],
          },
        ],
        total_duplicate_files: 1,
        total_reclaimable_bytes: 2048,
      });
    }

    if (url === "/api/topics" && method === "GET") {
      return jsonResponse({
        method_used: "kmeans",
        used_llm_naming: false,
        collections: [
          {
            topic_id: 1,
            name: "Machine Learning",
            method: "kmeans",
            keywords: ["gradient", "neural", "training"],
            doc_count: 2,
            files: [
              {
                file_id: 11,
                filename: "ml_intro.md",
                path: "C:\\Notes\\ml_intro.md",
                ext: ".md",
                size_bytes: 1500,
                mtime_ns: 1700000000000000000,
              },
              {
                file_id: 12,
                filename: "deep_learning.md",
                path: "C:\\Notes\\deep_learning.md",
                ext: ".md",
                size_bytes: 2200,
                mtime_ns: 1700000000000000000,
              },
            ],
          },
        ],
        unclustered_files: [],
      });
    }

    if (url === "/api/topics/combine/preview" && method === "POST") {
      return jsonResponse({
        destination_path: "C:\\Notes\\ml_merged.md",
        output_format: "md",
        destination_exists: false,
        source_files: [
          { file_id: 11, filename: "ml_intro.md", path: "C:\\Notes\\ml_intro.md", size_bytes: 1500 },
          { file_id: 12, filename: "deep_learning.md", path: "C:\\Notes\\deep_learning.md", size_bytes: 2200 },
        ],
      });
    }

    if (url === "/api/topics/combine/execute" && method === "POST") {
      return jsonResponse({
        destination_path: "C:\\Notes\\ml_merged.md",
        output_format: "md",
        files_combined: 2,
        bytes_written: 3812,
      });
    }

    if (url.startsWith("/api/health/audit")) {
      return jsonResponse({
        stats: {
          total_files: 6,
          indexed_files: 5,
          needs_ocr_files: 0,
          failed_files: 0,
          timed_out_files: 1,
          skipped_files: 0,
          deleted_files: 0,
          total_chunks: 14,
          pending_embeddings: 0,
          pending_vector_deletes: 0,
        },
        vector_count: 14,
        fts_chunk_parity_ok: true,
        vector_chunk_parity_ok: true,
        flagged_files: [
          {
            file_id: 99,
            filename: "slow_scan.pdf",
            path: "C:\\Notes\\slow_scan.pdf",
            ext: ".pdf",
            status: "timeout",
            retry_count: 1,
            error_message: "Extraction exceeded per-file timeout of 30.0s.",
          },
        ],
        recent_audit: [
          {
            id: 1,
            timestamp_utc: "2026-12-03T00:00:00Z",
            actor: "policy",
            operation: "boot",
            source_path: "session",
            destination_path: null,
            approval_status: "enforced",
            outcome: "success",
            details: {},
          },
        ],
        resources: {
          cpu_percent: 12.5,
          ram_used_mb: 7200,
          ram_total_mb: 16384,
          ram_percent: 44.0,
          process_rss_mb: 420,
          gpu_available: true,
          gpu_name: "RTX 5050 Laptop GPU",
          vram_allocated_mb: 224,
          vram_total_mb: 8151,
          sqlite_db_bytes: 524288,
          vector_store_bytes: 1048576,
          total_index_storage_bytes: 1572864,
        },
        drift: {
          missing_files: [],
          changed_files: [],
          unindexed_files: [],
          unsupported_files: [".exe"],
          sqlite_integrity_ok: true,
          fts_integrity_ok: true,
        },
      });
    }

    return jsonResponse({ detail: `Unhandled mock route: ${method} ${url}` }, 404);
  });
}

describe("FileMind React Dashboard", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    window.localStorage.clear();
    delete document.documentElement.dataset.theme;
  });

  it("renders strictly four primary dashboard tabs and defaults to Read-Only", async () => {
    vi.stubGlobal("fetch", buildFetchMock());
    render(<App />);

    const nav = screen.getByRole("navigation", { name: /primary dashboard modules/i });
    const tabs = within(nav).getAllByRole("button");
    expect(tabs).toHaveLength(4);
    expect(tabs.map((b) => b.textContent)).toEqual([
      "Chat",
      "Exact Duplicate Detection",
      "Topic Organization",
      "Health Audit",
    ]);

    await waitFor(() => {
      expect(screen.getByText(/Indexed: 5 files \(14 vecs\)/i)).toBeInTheDocument();
    });
    expect(screen.getByRole("button", { name: /Read-Only/i })).toBeInTheDocument();
  });

  it("supports chat query, preview modal, and honest OS open status", async () => {
    vi.stubGlobal("fetch", buildFetchMock());
    const user = userEvent.setup();
    render(<App />);

    await user.type(screen.getByLabelText("Chat prompt input"), "Find my notes about RAG");
    await user.click(screen.getByRole("button", { name: /Send/i }));

    await waitFor(() => {
      expect(screen.getByText("#1 rag_notes.pdf")).toBeInTheDocument();
    });
    expect(screen.getByText("Page 3")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Preview Text/i }));
    await waitFor(() => {
      expect(screen.getByText("Detailed RAG excerpt from page 3.")).toBeInTheDocument();
    });
    await user.click(screen.getByRole("button", { name: "Close preview" }));

    await user.click(screen.getByRole("button", { name: /Open Document/i }));
    await waitFor(() => {
      expect(screen.getByText(/section navigation not supported by OS launcher/i)).toBeInTheDocument();
    });
  });

  it("switches across Exact Duplicate Detection, Topic Organization, Health Audit, and Settings Drawer", async () => {
    vi.stubGlobal(
      "fetch",
      buildFetchMock({ readOnly: false, allowDelete: false, allowCombine: true }),
    );
    const user = userEvent.setup();
    render(<App />);

    // 1. Exact Duplicate Detection
    await user.click(screen.getByRole("button", { name: "Exact Duplicate Detection" }));
    await waitFor(() => {
      expect(screen.getByText("ml_notes_copy.md")).toBeInTheDocument();
    });
    expect(screen.queryByRole("button", { name: /Recycle/i })).not.toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: /Remove All Duplicates/i }),
    ).not.toBeInTheDocument();

    // 2. Topic Organization + user-selected combination
    await user.click(screen.getByRole("button", { name: "Topic Organization" }));
    await waitFor(() => {
      expect(screen.getByText("Machine Learning")).toBeInTheDocument();
    });
    await user.click(screen.getByRole("button", { name: /Select Group/i }));
    await user.click(
      screen.getByRole("button", { name: /Step 1: Preview Combined Destination/i }),
    );
    await waitFor(() => {
      expect(screen.getByText(/Manifest Ready:/i)).toBeInTheDocument();
    });
    await user.click(
      screen.getByLabelText(/Confirm creating combined file/i),
    );
    await user.click(
      screen.getByRole("button", { name: /Step 2: Confirm & Generate Combined Document/i }),
    );
    await waitFor(() => {
      expect(screen.getByText(/Combined document created!/i)).toBeInTheDocument();
    });

    // 3. Health Audit
    await user.click(screen.getByRole("button", { name: "Health Audit" }));
    await waitFor(() => {
      expect(screen.getByText("slow_scan.pdf")).toBeInTheDocument();
    });
    expect(screen.getByText(/RTX 5050 Laptop GPU/i)).toBeInTheDocument();

    // 4. Settings & Indexing Drawer
    await user.click(screen.getByRole("button", { name: /Open Settings and Indexing Drawer/i }));
    await waitFor(() => {
      expect(screen.getByText(/Timed out: slow.pdf/i)).toBeInTheDocument();
    });
    expect(
      screen.getByText(/Already indexed files will be skipped automatically/i),
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Blocks all file creation, moves, renames, copies, and deletions/i),
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Temporarily permits only the checked operations below/i),
    ).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Timed Out/i }));
    await waitFor(() => {
      expect(screen.getByText(/C:\\Notes\\slow\.pdf \(timeout\)/i)).toBeInTheDocument();
    });
    const timeoutInput = screen.getByLabelText(/Per-File Timeout/i);
    await user.clear(timeoutInput);
    await user.type(timeoutInput, "45");
    await user.click(screen.getByRole("button", { name: /Apply Limits/i }));
    await waitFor(() => {
      expect(screen.getByText(/Saved runtime indexing configuration/i)).toBeInTheDocument();
    });
  });

  it("supports direct search mode and confirmed duplicate Recycle Bin action when scoped", async () => {
    vi.stubGlobal(
      "fetch",
      buildFetchMock({ readOnly: false, allowDelete: true, allowCombine: true }),
    );
    const user = userEvent.setup();
    render(<App />);

    await user.click(screen.getByRole("tab", { name: /Direct Search/i }));
    await user.type(screen.getByLabelText("Direct search query"), "rag");
    await user.click(screen.getByRole("button", { name: "Search" }));
    await waitFor(() => {
      expect(screen.getByText("Cosine 0.880")).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: "Exact Duplicate Detection" }));
    await waitFor(() => {
      expect(screen.getByText("ml_notes_copy.md")).toBeInTheDocument();
    });
    const recycleButtons = screen.getAllByRole("button", { name: /Recycle/i });
    await user.click(recycleButtons[1]);
    await waitFor(() => {
      expect(
        screen.getByRole("button", { name: /Confirm Move to Recycle Bin/i }),
      ).toBeInTheDocument();
    });
    await user.click(screen.getByRole("button", { name: /Confirm Move to Recycle Bin/i }));
    await waitFor(() => {
      expect(screen.getByText(/Operation completed: moved/i)).toBeInTheDocument();
    });

    // Also test Remove All Duplicates workflow in Write Mode with delete scope
    const removeAllBtn = screen.getByRole("button", { name: /Remove All Duplicates \(1\)/i });
    await user.click(removeAllBtn);
    const bulkDialog = await screen.findByRole("dialog", { name: /Confirm Remove All Duplicates/i });
    expect(within(bulkDialog).getByText("KEEP")).toBeInTheDocument();
    expect(within(bulkDialog).getByText("RECYCLE")).toBeInTheDocument();

    await user.selectOptions(within(bulkDialog).getByLabelText(/Which copy should be kept/i), "shortest_path");
    await user.click(
      within(bulkDialog).getByRole("button", { name: /Confirm Move 1 Duplicates to Recycle Bin/i }),
    );
    await waitFor(() => {
      expect(
        screen.getByText(/Moved 1 duplicate copy\/copies to Recycle Bin, keeping 1 original file/i),
      ).toBeInTheDocument();
    });
  });

  it("toggles dark mode and persists preference across renders", async () => {
    vi.stubGlobal("fetch", buildFetchMock());
    const user = userEvent.setup();
    const { unmount } = render(<App />);

    expect(document.documentElement.dataset.theme).toBe("light");
    const toggleToDark = screen.getByRole("button", { name: /Switch to dark mode/i });
    await user.click(toggleToDark);

    expect(document.documentElement.dataset.theme).toBe("dark");
    expect(window.localStorage.getItem("filemind-theme")).toBe("dark");
    expect(screen.getByRole("button", { name: /Switch to light mode/i })).toHaveAttribute(
      "aria-pressed",
      "true",
    );

    unmount();
    render(<App />);
    expect(document.documentElement.dataset.theme).toBe("dark");
    await user.click(screen.getByRole("button", { name: /Switch to light mode/i }));
    expect(document.documentElement.dataset.theme).toBe("light");
    expect(window.localStorage.getItem("filemind-theme")).toBe("light");
  });
});
