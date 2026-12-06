import { useEffect, useState } from "react";
import { Copy, ExternalLink, Eye, RefreshCw, ShieldAlert, Trash2 } from "lucide-react";
import { api } from "../api/client";
import type {
  ExactDuplicateFileOut,
  ExactDuplicatesResponse,
  HealthResponse,
} from "../types/api";
import { formatBytes, formatMtime } from "../utils/format";

interface ExactDuplicatesViewProps {
  health: HealthResponse | null;
  onPreviewFile: (path: string) => void;
  onOpenDocument: (path: string) => void;
  onOpenSettings: () => void;
}

export function ExactDuplicatesView({
  health,
  onPreviewFile,
  onOpenDocument,
  onOpenSettings,
}: ExactDuplicatesViewProps) {
  const [report, setReport] = useState<ExactDuplicatesResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [deleteCandidate, setDeleteCandidate] = useState<ExactDuplicateFileOut | null>(null);
  const [deleteMessage, setDeleteMessage] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);

  async function loadDuplicates() {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getExactDuplicates();
      setReport(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void loadDuplicates();
  }, []);

  const canSafeDelete =
    health !== null && !health.read_only && health.write_scopes.allow_delete;

  async function handleConfirmDelete() {
    if (!deleteCandidate) return;
    setDeleting(true);
    setError(null);
    setDeleteMessage(null);
    try {
      const res = await api.executeFsOperation({
        operation: "safe_delete",
        source_path: deleteCandidate.path,
        reason: "User explicitly confirmed moving exact SHA-256 duplicate to Recycle Bin.",
        confirm: true,
      });
      setDeleteMessage(
        `Operation ${res.status}: moved ${deleteCandidate.filename} (${res.source_path}) to Recycle Bin.`,
      );
      setDeleteCandidate(null);
      await loadDuplicates();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setDeleting(false);
    }
  }

  return (
    <div>
      <div className="card" style={{ marginBottom: "1rem" }}>
        <div className="card-header">
          <div>
            <h2 className="card-title">Exact Duplicate Detection</h2>
            <p className="card-subtitle">
              Identifies ONLY byte-for-byte identical files verified via full-content SHA-256 hashing.
              Semantically similar documents are excluded, and nothing is ever deleted automatically.
            </p>
          </div>
          <button type="button" className="btn btn-primary" disabled={loading} onClick={() => void loadDuplicates()}>
            <RefreshCw size={14} />
            <span>{loading ? "Scanning..." : "Scan Exact Duplicates"}</span>
          </button>
        </div>

        <div className="kpi-grid" style={{ marginBottom: 0 }}>
          <div className="kpi-card">
            <div className="kpi-label">Identical SHA-256 Groups</div>
            <div className="kpi-value">{report?.groups.length ?? 0}</div>
            <div className="kpi-hint">Exact content matches only</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Total Duplicate Files</div>
            <div className="kpi-value">{report?.total_duplicate_files ?? 0}</div>
            <div className="kpi-hint">Across all indexed filenames</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Potential Reclaimable Space</div>
            <div className="kpi-value">{formatBytes(report?.total_reclaimable_bytes ?? 0)}</div>
            <div className="kpi-hint">If keeping one copy per group</div>
          </div>
        </div>
      </div>

      {error && <div className="alert alert-danger">{error}</div>}
      {deleteMessage && <div className="alert alert-success">{deleteMessage}</div>}

      {!canSafeDelete && (
        <div className="alert alert-info">
          <span>
            Read-Only / Delete-Disabled protection active: exact duplicates can be inspected,
            previewed, and opened safely. Enable session Write Mode with{" "}
            <strong>Safe Delete (Recycle Bin)</strong> scope only if you wish to move a confirmed
            duplicate copy to the Recycle Bin.
          </span>
          <button type="button" className="btn btn-sm" onClick={onOpenSettings}>
            Permissions
          </button>
        </div>
      )}

      {deleteCandidate && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Confirm Recycle Bin Delete">
          <div className="modal-card" style={{ width: "min(560px, 94vw)" }}>
            <div className="modal-header">
              <div className="row-gap">
                <ShieldAlert size={18} color="var(--danger)" />
                <strong>Confirm Move to Recycle Bin</strong>
              </div>
            </div>
            <div className="modal-body">
              <p style={{ margin: 0 }}>
                Are you sure you want to move this exact duplicate copy to the Windows Recycle Bin?
              </p>
              <div className="card" style={{ background: "var(--bg-muted)" }}>
                <div>
                  <strong>{deleteCandidate.filename}</strong> ({formatBytes(deleteCandidate.size_bytes)})
                </div>
                <div className="path-text">{deleteCandidate.path}</div>
                <div style={{ fontSize: "0.78rem", color: "var(--text-secondary)", marginTop: "0.25rem" }}>
                  Modified: {formatMtime(deleteCandidate.mtime_utc, deleteCandidate.mtime_ns)}
                </div>
              </div>
              <div className="row-gap" style={{ justifyContent: "flex-end" }}>
                <button
                  type="button"
                  className="btn"
                  disabled={deleting}
                  onClick={() => setDeleteCandidate(null)}
                >
                  Cancel
                </button>
                <button
                  type="button"
                  className="btn btn-danger"
                  disabled={deleting}
                  onClick={() => void handleConfirmDelete()}
                >
                  {deleting ? "Moving..." : "Confirm Move to Recycle Bin"}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {report && report.groups.length === 0 ? (
        <div className="card">
          <div style={{ color: "var(--text-secondary)", fontSize: "0.92rem" }}>
            No exact SHA-256 duplicate files found across your indexed collection.
          </div>
        </div>
      ) : (
        <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
          {(report?.groups ?? []).map((group, idx) => (
            <section key={group.sha256} className="card">
              <div className="card-header">
                <div>
                  <div className="row-gap">
                    <Copy size={16} />
                    <strong>
                      Duplicate Group #{idx + 1} ({group.files.length} identical copies)
                    </strong>
                    <span className="badge badge-accent">{formatBytes(group.file_size_bytes)} each</span>
                    <span className="badge badge-warning">
                      Reclaimable {formatBytes(group.reclaimable_bytes)}
                    </span>
                  </div>
                  <div className="path-text" style={{ marginTop: "0.2rem" }}>
                    SHA-256: {group.sha256}
                  </div>
                </div>
              </div>

              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Filename</th>
                      <th>Full Path</th>
                      <th>Size</th>
                      <th>Modified Date</th>
                      <th>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {group.files.map((file) => (
                      <tr key={file.file_id}>
                        <td>
                          <strong>{file.filename}</strong>{" "}
                          <span className="badge">{file.ext}</span>
                        </td>
                        <td className="path-text">{file.path}</td>
                        <td>{formatBytes(file.size_bytes)}</td>
                        <td>{formatMtime(file.mtime_utc, file.mtime_ns)}</td>
                        <td>
                          <div className="row-gap">
                            <button
                              type="button"
                              className="btn btn-sm"
                              onClick={() => onPreviewFile(file.path)}
                            >
                              <Eye size={13} />
                              <span>Preview</span>
                            </button>
                            <button
                              type="button"
                              className="btn btn-primary btn-sm"
                              onClick={() => onOpenDocument(file.path)}
                            >
                              <ExternalLink size={13} />
                              <span>Open</span>
                            </button>
                            {canSafeDelete && (
                              <button
                                type="button"
                                className="btn btn-danger btn-sm"
                                onClick={() => setDeleteCandidate(file)}
                              >
                                <Trash2 size={13} />
                                <span>Recycle</span>
                              </button>
                            )}
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          ))}
        </div>
      )}
    </div>
  );
}
