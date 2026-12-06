import { useEffect, useState } from "react";
import {
  FolderPlus,
  Lock,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  Trash2,
  X,
} from "lucide-react";
import { api } from "../api/client";
import type {
  HealthResponse,
  IndexingSettingsOut,
  IndexJobStateOut,
  ProfileReportOut,
  WriteScopes,
} from "../types/api";
import { basename, formatBytes, formatDuration, formatEpoch } from "../utils/format";

interface SettingsIndexingDrawerProps {
  open: boolean;
  onClose: () => void;
  health: HealthResponse | null;
  jobState: IndexJobStateOut | null;
  onRefreshState: () => Promise<void>;
}

const DEFAULT_SCOPES: WriteScopes = {
  allow_create_dir: false,
  allow_copy: false,
  allow_move: false,
  allow_rename: false,
  allow_delete: false,
  allow_combine: false,
};

export function SettingsIndexingDrawer({
  open,
  onClose,
  health,
  jobState,
  onRefreshState,
}: SettingsIndexingDrawerProps) {
  const [newRoot, setNewRoot] = useState("");
  const [persistRoot, setPersistRoot] = useState(true);
  const [profileReport, setProfileReport] = useState<ProfileReportOut | null>(null);
  const [settings, setSettings] = useState<IndexingSettingsOut | null>(null);
  const [timeoutSec, setTimeoutSec] = useState("30");
  const [dataBlobMb, setDataBlobMb] = useState("2");

  const [writeModeTarget, setWriteModeTarget] = useState(false);
  const [confirmWrite, setConfirmWrite] = useState(false);
  const [scopes, setScopes] = useState<WriteScopes>(DEFAULT_SCOPES);

  const [busy, setBusy] = useState(false);
  const [activeBucket, setActiveBucket] = useState<
    "indexed" | "unchanged" | "skipped" | "failed" | "timed_out" | "remaining" | null
  >(null);
  const [notice, setNotice] = useState<{ kind: "info" | "success" | "danger"; text: string } | null>(
    null,
  );

  useEffect(() => {
    if (!open) return;
    api
      .getIndexingSettings()
      .then((cfg) => {
        setSettings(cfg);
        setTimeoutSec(String(cfg.per_file_timeout_seconds));
        setDataBlobMb(String(cfg.max_data_blob_mb));
      })
      .catch(() => {
        // Ignore transient offline error
      });
  }, [open]);

  useEffect(() => {
    if (health) {
      setWriteModeTarget(!health.read_only);
      setScopes(health.write_scopes);
      setConfirmWrite(!health.read_only);
    }
  }, [health]);

  if (!open) return null;

  async function runAction(label: string, fn: () => Promise<void>) {
    setBusy(true);
    setNotice(null);
    try {
      await fn();
      await onRefreshState();
      setNotice({ kind: "success", text: label });
    } catch (err) {
      setNotice({
        kind: "danger",
        text: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setBusy(false);
    }
  }

  async function handleSavePermissions() {
    const readOnly = !writeModeTarget;
    await runAction(
      readOnly
        ? "Switched back to strict Read-Only posture."
        : "Updated session Write Mode & granular scopes.",
      async () => {
        await api.setPermissionsMode({
          read_only: readOnly,
          scopes: readOnly ? DEFAULT_SCOPES : scopes,
          confirm_write_activation: readOnly ? false : confirmWrite,
        });
      },
    );
  }

  const fileBuckets: Array<{
    key: "indexed" | "unchanged" | "skipped" | "failed" | "timed_out" | "remaining";
    label: string;
    count: number;
    items: string[];
  }> = [
    {
      key: "indexed",
      label: "Newly Indexed",
      count: jobState?.files_indexed ?? 0,
      items: jobState?.indexed_files_list ?? [],
    },
    {
      key: "unchanged",
      label: "Already Indexed (Skipped)",
      count: jobState?.files_skipped_unchanged ?? 0,
      items: jobState?.unchanged_files_list ?? [],
    },
    {
      key: "skipped",
      label: "Excluded / Skipped",
      count: jobState?.files_skipped_limit_or_cloud ?? 0,
      items: jobState?.skipped_files_list ?? [],
    },
    {
      key: "failed",
      label: "Failed",
      count: jobState?.files_failed ?? 0,
      items: jobState?.failed_files_list ?? [],
    },
    {
      key: "timed_out",
      label: "Timed Out",
      count: jobState?.files_timed_out ?? 0,
      items: jobState?.timed_out_files_list ?? [],
    },
    {
      key: "remaining",
      label: "Remaining",
      count: jobState?.files_remaining ?? 0,
      items: jobState?.remaining_files_list ?? [],
    },
  ];
  const selectedBucket = fileBuckets.find((b) => b.key === activeBucket) ?? null;

  return (
    <div className="overlay-backdrop" role="dialog" aria-modal="true" aria-label="Settings and Indexing Drawer">
      <div className="drawer-panel">
        <div className="drawer-header">
          <div>
            <strong>Workspace Settings, Live Indexing &amp; Permissions</strong>
            <div className="card-subtitle">Local-first controls — nothing leaves your device</div>
          </div>
          <button type="button" className="btn btn-sm" onClick={onClose} aria-label="Close settings drawer">
            <X size={16} />
          </button>
        </div>

        <div className="drawer-body">
          {notice && (
            <div className={`alert alert-${notice.kind}`}>
              <span>{notice.text}</span>
              <button type="button" className="btn btn-sm" onClick={() => setNotice(null)}>
                Dismiss
              </button>
            </div>
          )}

          {/* 1. Approved Folders */}
          <section className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Approved Local Folders</h3>
                <p className="card-subtitle">Only explicitly approved directories can be indexed or opened.</p>
              </div>
              <button
                type="button"
                className="btn btn-sm"
                disabled={busy || (health?.approved_roots.length ?? 0) === 0}
                onClick={() =>
                  runAction("Dry-run folder profile complete.", async () => {
                    const rep = await api.profileWorkspace();
                    setProfileReport(rep);
                  })
                }
              >
                Dry-Run Profile
              </button>
            </div>

            <div className="row-gap" style={{ marginBottom: "0.75rem" }}>
              <input
                type="text"
                className="input"
                style={{ flex: 1 }}
                placeholder="e.g. C:\Users\Name\Documents\Engineering"
                value={newRoot}
                onChange={(e) => setNewRoot(e.target.value)}
                aria-label="Approved folder path"
              />
              <button
                type="button"
                className="btn btn-primary"
                disabled={busy || !newRoot.trim()}
                onClick={() =>
                  runAction("Added approved folder.", async () => {
                    await api.addRoot(newRoot.trim(), persistRoot);
                    setNewRoot("");
                  })
                }
              >
                <FolderPlus size={15} />
                <span>Add Root</span>
              </button>
            </div>

            <label className="checkbox-row" style={{ marginBottom: "0.7rem" }}>
              <input
                type="checkbox"
                checked={persistRoot}
                onChange={(e) => setPersistRoot(e.target.checked)}
              />
              <span>Persist approved folders locally in `config/local_settings.yaml`</span>
            </label>

            {(health?.approved_roots ?? []).length === 0 ? (
              <div className="alert alert-warning" style={{ marginBottom: 0 }}>
                No folders added yet. Add a folder path above to begin indexing.
              </div>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: "0.45rem" }}>
                {(health?.approved_roots ?? []).map((rootPath) => (
                  <div
                    key={rootPath}
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: "0.5rem",
                      padding: "0.45rem 0.65rem",
                      background: "var(--bg-muted)",
                      borderRadius: "6px",
                      border: "1px solid var(--border)",
                    }}
                  >
                    <span className="path-text">{rootPath}</span>
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={busy}
                      onClick={() =>
                        runAction(`Removed folder ${rootPath}`, async () => {
                          await api.removeRoot(rootPath, persistRoot);
                        })
                      }
                      aria-label={`Remove ${rootPath}`}
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>
                ))}
              </div>
            )}

            {profileReport && (
              <div
                style={{
                  marginTop: "0.85rem",
                  background: "var(--bg-muted)",
                  border: "1px solid var(--border)",
                  borderRadius: "8px",
                  padding: "0.75rem",
                  fontSize: "0.82rem",
                }}
              >
                <strong>Dry-Run Summary:</strong>{" "}
                {profileReport.supported_files.toLocaleString()} supported files (
                {formatBytes(profileReport.supported_bytes)}),{" "}
                {profileReport.oversized_supported_files} oversized/data-blob skipped, ~
                {profileReport.estimated_chunks_conservative.toLocaleString()} est. chunks (
                {profileReport.estimated_vectors_f16_mb.toFixed(1)} MB float16).
              </div>
            )}
          </section>

          {/* 2. Live Indexing Monitor & Timeout Config */}
          <section className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Live Indexing &amp; Per-File Timeout</h3>
                <p className="card-subtitle">
                  Stage: <strong>{jobState?.stage ?? "idle"}</strong> · Status:{" "}
                  <strong>{jobState?.status ?? "idle"}</strong>
                </p>
              </div>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={health?.watcher_running ?? false}
                  disabled={busy || (health?.approved_roots.length ?? 0) === 0}
                  onChange={(e) =>
                    runAction(
                      e.target.checked ? "Live Watchdog monitor enabled." : "Live Watchdog stopped.",
                      async () => {
                        await api.toggleWatcher(e.target.checked);
                      },
                    )
                  }
                />
                <span>Live Auto-Sync</span>
              </label>
            </div>

            <div className="row-gap" style={{ marginBottom: "0.85rem" }}>
              <button
                type="button"
                className="btn btn-primary"
                disabled={busy || jobState?.running || (health?.approved_roots.length ?? 0) === 0}
                onClick={() =>
                  runAction("Indexing job started.", async () => {
                    await api.startIndexing(false);
                  })
                }
              >
                <Play size={14} />
                <span>Start Indexing</span>
              </button>

              <button
                type="button"
                className="btn"
                disabled={busy || !jobState?.running}
                onClick={() =>
                  runAction("Pause requested.", async () => {
                    await api.pauseIndexing();
                  })
                }
              >
                <Pause size={14} />
                <span>Pause</span>
              </button>

              <button
                type="button"
                className="btn"
                disabled={busy || jobState?.running || (health?.approved_roots.length ?? 0) === 0}
                onClick={() =>
                  runAction("Resumed incremental indexing.", async () => {
                    await api.resumeIndexing();
                  })
                }
              >
                <RefreshCw size={14} />
                <span>Resume</span>
              </button>

              <button
                type="button"
                className="btn"
                disabled={busy || jobState?.running || (health?.approved_roots.length ?? 0) === 0}
                onClick={() =>
                  runAction("Retrying failed & timed-out files.", async () => {
                    await api.retryFailedIndexing();
                  })
                }
              >
                <RotateCcw size={14} />
                <span>Retry Failed</span>
              </button>
            </div>

            <div style={{ marginBottom: "0.75rem" }}>
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  fontSize: "0.82rem",
                  marginBottom: "0.3rem",
                }}
              >
                <span>
                  Progress: <strong>{jobState?.files_scanned ?? 0}</strong> /{" "}
                  <strong>{jobState?.files_total ?? 0}</strong> files (
                  <strong>{jobState?.progress_pct ?? 0}%</strong>)
                </span>
                <span>
                  Started: {formatEpoch(jobState?.started_at_epoch ?? null)} · Elapsed:{" "}
                  <strong>{formatDuration(jobState?.elapsed_seconds ?? 0)}</strong>
                </span>
              </div>
              <div className="progress-track">
                <div
                  className="progress-fill"
                  style={{ width: `${Math.min(100, jobState?.progress_pct ?? 0)}%` }}
                />
              </div>
            </div>

            {jobState?.current_path && (
              <div
                style={{
                  background: "var(--bg-muted)",
                  border: "1px solid var(--border)",
                  borderRadius: "6px",
                  padding: "0.5rem 0.65rem",
                  marginBottom: "0.75rem",
                }}
              >
                <div style={{ fontSize: "0.78rem", fontWeight: 600 }}>
                  Current File: {basename(jobState.current_path)}
                </div>
                <div className="path-text">{jobState.current_path}</div>
              </div>
            )}

            <div
              className="alert alert-info"
              style={{ marginBottom: "0.65rem", fontSize: "0.8rem", padding: "0.55rem 0.75rem" }}
            >
              <span>
                Note: <strong>Already indexed files will be skipped automatically</strong> during
                incremental scans when unchanged. Click any category card below to inspect exact
                files, or click <strong>Retry Failed</strong> to re-process timed-out/failed files.
              </span>
            </div>

            <div
              className="kpi-grid"
              style={{ gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: "0.5rem" }}
            >
              {fileBuckets.map((bucket) => {
                const isSelected = activeBucket === bucket.key;
                return (
                  <button
                    key={bucket.key}
                    type="button"
                    className="kpi-card"
                    onClick={() =>
                      setActiveBucket((prev) => (prev === bucket.key ? null : bucket.key))
                    }
                    style={{
                      padding: "0.55rem 0.65rem",
                      textAlign: "left",
                      borderColor: isSelected ? "var(--accent)" : undefined,
                      background: isSelected ? "var(--accent-soft)" : undefined,
                    }}
                  >
                    <div className="kpi-label">{bucket.label}</div>
                    <div className="kpi-value" style={{ fontSize: "1.05rem" }}>
                      {bucket.count}
                    </div>
                    <div className="kpi-hint" style={{ fontSize: "0.7rem" }}>
                      {isSelected ? "Hide file list" : "Click to inspect"}
                    </div>
                  </button>
                );
              })}
            </div>

            {selectedBucket && (
              <div style={{ marginBottom: "0.75rem" }}>
                <div className="field-label">
                  {selectedBucket.label} Files ({selectedBucket.items.length}
                  {selectedBucket.count > selectedBucket.items.length
                    ? ` shown of ${selectedBucket.count}`
                    : ""}
                  )
                </div>
                <div className="log-terminal" style={{ maxHeight: 150 }}>
                  {selectedBucket.items.length > 0
                    ? selectedBucket.items.join("\n")
                    : `No files in "${selectedBucket.label}" for this run yet.`}
                </div>
              </div>
            )}

            <div className="form-grid" style={{ marginBottom: "0.75rem" }}>
              <div>
                <label className="field-label" htmlFor="per-file-timeout">
                  Per-File Timeout (seconds, 0 = disabled)
                </label>
                <input
                  id="per-file-timeout"
                  type="number"
                  min={0}
                  max={600}
                  step="1"
                  className="input"
                  value={timeoutSec}
                  onChange={(e) => setTimeoutSec(e.target.value)}
                />
              </div>
              <div>
                <label className="field-label" htmlFor="max-data-blob">
                  Max CSV/HTML Cap (MB)
                </label>
                <input
                  id="max-data-blob"
                  type="number"
                  min={0}
                  max={100}
                  step="1"
                  className="input"
                  value={dataBlobMb}
                  onChange={(e) => setDataBlobMb(e.target.value)}
                />
              </div>
              <div style={{ display: "flex", alignItems: "flex-end" }}>
                <button
                  type="button"
                  className="btn"
                  disabled={busy}
                  onClick={() =>
                    runAction("Saved runtime indexing configuration.", async () => {
                      const updated = await api.updateIndexingSettings({
                        per_file_timeout_seconds: Number(timeoutSec),
                        max_data_blob_mb: Number(dataBlobMb),
                      });
                      setSettings(updated);
                    })
                  }
                >
                  Apply Limits
                </button>
              </div>
            </div>
            {settings && (
              <div className="card-subtitle" style={{ marginBottom: "0.65rem" }}>
                Vector Precision: <strong>{settings.vector_dtype}</strong> · Default Top-K:{" "}
                <strong>{settings.default_top_k}</strong> · Semantic Floor:{" "}
                <strong>{settings.min_semantic_score}</strong>
              </div>
            )}

            <div className="field-label">Live Processing Log</div>
            <div className="log-terminal">
              {(jobState?.recent_logs ?? []).length > 0
                ? jobState?.recent_logs.join("\n")
                : "Idle. Waiting to start indexing..."}
            </div>
          </section>

          {/* 3. Session Security & Write Scopes */}
          <section className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Security Posture &amp; Write Scopes</h3>
                <p className="card-subtitle">
                  Always boots in strict Read-Only mode. Enabling Write Mode stays session-only.
                </p>
              </div>
              <span className={`badge ${health?.read_only ? "badge-success" : "badge-warning"}`}>
                {health?.read_only ? <Lock size={12} /> : <ShieldAlert size={12} />}
                <span>{health?.read_only ? "Read-Only" : "Write Mode"}</span>
              </span>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: "0.55rem", marginBottom: "0.75rem" }}>
              <label className="checkbox-row" style={{ alignItems: "flex-start" }}>
                <input
                  type="radio"
                  name="perm-mode"
                  style={{ marginTop: "0.2rem" }}
                  checked={!writeModeTarget}
                  onChange={() => {
                    setWriteModeTarget(false);
                    setConfirmWrite(false);
                  }}
                />
                <div>
                  <strong>Strict Read-Only Mode (Recommended)</strong>
                  <div className="card-subtitle" style={{ marginTop: "0.1rem", fontSize: "0.79rem" }}>
                    Blocks all file creation, moves, renames, copies, and deletions. Only indexing,
                    searching, text previews, and opening documents are permitted.
                  </div>
                </div>
              </label>
              <label className="checkbox-row" style={{ alignItems: "flex-start" }}>
                <input
                  type="radio"
                  name="perm-mode"
                  style={{ marginTop: "0.2rem" }}
                  checked={writeModeTarget}
                  onChange={() => setWriteModeTarget(true)}
                />
                <div>
                  <strong>Session Write Mode (Granular Scopes)</strong>
                  <div className="card-subtitle" style={{ marginTop: "0.1rem", fontSize: "0.79rem" }}>
                    Temporarily permits only the checked operations below after explicit user
                    confirmation, and resets back to Read-Only automatically when the server restarts.
                  </div>
                </div>
              </label>
            </div>

            {writeModeTarget && (
              <div
                style={{
                  background: "var(--warning-soft)",
                  border: "1px solid var(--warning-border)",
                  borderRadius: "8px",
                  padding: "0.75rem",
                  marginBottom: "0.75rem",
                }}
              >
                <div className="form-grid" style={{ marginBottom: "0.65rem" }}>
                  {(
                    [
                      ["allow_combine", "Combine Selected Docs"],
                      ["allow_create_dir", "Create Directories"],
                      ["allow_copy", "Copy Files"],
                      ["allow_move", "Move Files"],
                      ["allow_rename", "Rename Files"],
                      ["allow_delete", "Safe Delete (Recycle Bin)"],
                    ] as Array<[keyof WriteScopes, string]>
                  ).map(([key, label]) => (
                    <label key={key} className="checkbox-row">
                      <input
                        type="checkbox"
                        checked={scopes[key]}
                        onChange={(e) => setScopes((prev) => ({ ...prev, [key]: e.target.checked }))}
                      />
                      <span>{label}</span>
                    </label>
                  ))}
                </div>

                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={confirmWrite}
                    onChange={(e) => setConfirmWrite(e.target.checked)}
                  />
                  <strong>I explicitly confirm activating session Write Mode</strong>
                </label>
              </div>
            )}

            <button
              type="button"
              className="btn btn-primary"
              disabled={busy || (writeModeTarget && !confirmWrite && (health?.read_only ?? true))}
              onClick={handleSavePermissions}
            >
              Save Permission Posture
            </button>
          </section>
        </div>
      </div>
    </div>
  );
}
