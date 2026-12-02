import { useEffect, useState } from "react";
import { Activity, Cpu, Database, HardDrive, Lock, RefreshCw, ShieldAlert } from "lucide-react";
import { api } from "../api/client";
import type { HealthAuditResponse, HealthResponse } from "../types/api";
import { formatBytes } from "../utils/format";

interface HealthAuditViewProps {
  health: HealthResponse | null;
  onOpenSettings: () => void;
}

export function HealthAuditView({ health, onOpenSettings }: HealthAuditViewProps) {
  const [audit, setAudit] = useState<HealthAuditResponse | null>(null);
  const [includeDrift, setIncludeDrift] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function loadAudit(withDrift = includeDrift) {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getHealthAudit(50, withDrift);
      setAudit(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void loadAudit(true);
  }, []);

  const stats = audit?.stats ?? health?.stats;
  const res = audit?.resources;
  const drift = audit?.drift;

  return (
    <div>
      <div className="card" style={{ marginBottom: "1rem" }}>
        <div className="card-header">
          <div>
            <h2 className="card-title">System Health Audit &amp; Integrity</h2>
            <p className="card-subtitle">
              Inspect index integrity (SQLite, FTS5, vector parity), filesystem drift, resource usage,
              permission posture, and recent audit logs. No files are altered during audit.
            </p>
          </div>
          <div className="row-gap">
            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={includeDrift}
                onChange={(e) => setIncludeDrift(e.target.checked)}
              />
              <span>Inspect Disk Drift</span>
            </label>
            <button
              type="button"
              className="btn btn-primary"
              disabled={loading}
              onClick={() => void loadAudit(includeDrift)}
            >
              <RefreshCw size={14} />
              <span>{loading ? "Auditing..." : "Run Health Audit"}</span>
            </button>
          </div>
        </div>

        {/* 1. Index Health KPIs */}
        <div className="kpi-grid">
          <div className="kpi-card">
            <div className="kpi-label">Indexed Files</div>
            <div className="kpi-value">{stats?.indexed_files ?? 0}</div>
            <div className="kpi-hint">{stats?.total_chunks ?? 0} chunks indexed</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Vectors Stored</div>
            <div className="kpi-value">{audit?.vector_count ?? health?.vector_count ?? 0}</div>
            <div className="kpi-hint">
              {stats?.pending_embeddings ?? 0} pending · {health?.vector_dtype ?? "float32"}
            </div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">FTS5 &amp; Vector Parity</div>
            <div className="kpi-value" style={{ fontSize: "1.05rem", marginTop: "0.4rem" }}>
              <span
                className={`badge ${
                  audit?.fts_chunk_parity_ok && audit?.vector_chunk_parity_ok
                    ? "badge-success"
                    : "badge-warning"
                }`}
              >
                FTS: {audit?.fts_chunk_parity_ok ? "OK" : "Mismatch"} · Vec:{" "}
                {audit?.vector_chunk_parity_ok ? "OK" : "Out of sync"}
              </span>
            </div>
            <div className="kpi-hint">
              Failed: {stats?.failed_files ?? 0} · Timed out: {stats?.timed_out_files ?? 0} · Needs OCR:{" "}
              {stats?.needs_ocr_files ?? 0}
            </div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Security Posture</div>
            <div className="kpi-value" style={{ fontSize: "1.05rem", marginTop: "0.4rem" }}>
              <span className={`badge ${health?.read_only ? "badge-success" : "badge-warning"}`}>
                {health?.read_only ? <Lock size={12} /> : <ShieldAlert size={12} />}
                <span>{health?.read_only ? "Read-Only" : "Write Mode Active"}</span>
              </span>
            </div>
            <div className="kpi-hint">
              <button
                type="button"
                className="btn btn-sm"
                style={{ marginTop: "0.25rem" }}
                onClick={onOpenSettings}
              >
                Configure Roots &amp; Scopes
              </button>
            </div>
          </div>
        </div>

        {/* 2. Resource & Storage Telemetry */}
        {res && (
          <div className="kpi-grid" style={{ marginBottom: 0 }}>
            <div className="kpi-card">
              <div className="kpi-label">
                <Cpu size={12} style={{ verticalAlign: "-1px", marginRight: 4 }} />
                CPU &amp; Process RAM
              </div>
              <div className="kpi-value" style={{ fontSize: "1.1rem" }}>
                {res.cpu_percent !== null && res.cpu_percent !== undefined
                  ? `${res.cpu_percent.toFixed(1)}% CPU`
                  : "CPU n/a"}
              </div>
              <div className="kpi-hint">
                System RAM: {res.ram_used_mb ? `${Math.round(res.ram_used_mb)} / ${Math.round(res.ram_total_mb ?? 0)} MB` : "n/a"} · App RSS:{" "}
                {res.process_rss_mb ? `${Math.round(res.process_rss_mb)} MB` : "n/a"}
              </div>
            </div>

            <div className="kpi-card">
              <div className="kpi-label">
                <Activity size={12} style={{ verticalAlign: "-1px", marginRight: 4 }} />
                GPU &amp; VRAM
              </div>
              <div className="kpi-value" style={{ fontSize: "1.02rem" }}>
                {res.gpu_available ? res.gpu_name ?? "CUDA GPU" : "CPU-Only Mode"}
              </div>
              <div className="kpi-hint">
                {res.gpu_available && res.vram_allocated_mb !== null && res.vram_allocated_mb !== undefined
                  ? `Allocated ${res.vram_allocated_mb.toFixed(0)} MB / ${Math.round(res.vram_total_mb ?? 0)} MB VRAM`
                  : "No active CUDA allocations"}
              </div>
            </div>

            <div className="kpi-card">
              <div className="kpi-label">
                <Database size={12} style={{ verticalAlign: "-1px", marginRight: 4 }} />
                SQLite &amp; Vector Storage
              </div>
              <div className="kpi-value" style={{ fontSize: "1.1rem" }}>
                {formatBytes(res.total_index_storage_bytes ?? 0)}
              </div>
              <div className="kpi-hint">
                DB: {formatBytes(res.sqlite_db_bytes ?? 0)} · Vectors:{" "}
                {formatBytes(res.vector_store_bytes ?? 0)}
              </div>
            </div>
          </div>
        )}
      </div>

      {error && <div className="alert alert-danger">{error}</div>}

      {/* 3. Filesystem Drift Inspection (M6 populates missing/changed/unindexed/unsupported) */}
      {drift && (
        <section className="card" style={{ marginBottom: "1rem" }}>
          <div className="card-header">
            <div>
              <div className="row-gap">
                <HardDrive size={16} />
                <h3 className="card-title">Filesystem &amp; Integrity Checks</h3>
              </div>
              <p className="card-subtitle">
                Compares indexed SQLite metadata cleanly against local files currently on disk.
              </p>
            </div>
            <div className="row-gap">
              <span className={`badge ${drift.sqlite_integrity_ok !== false ? "badge-success" : "badge-danger"}`}>
                SQLite: {drift.sqlite_integrity_ok !== false ? "Healthy" : "Check Failed"}
              </span>
              <span className={`badge ${drift.fts_integrity_ok !== false ? "badge-success" : "badge-danger"}`}>
                FTS5: {drift.fts_integrity_ok !== false ? "Consistent" : "Corrupt"}
              </span>
            </div>
          </div>

          <div className="kpi-grid" style={{ marginBottom: "0.75rem" }}>
            <div className="kpi-card">
              <div className="kpi-label">Missing Original Files</div>
              <div className="kpi-value">{drift.missing_files?.length ?? 0}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Modified Since Indexing</div>
              <div className="kpi-value">{drift.changed_files?.length ?? 0}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Unindexed Supported Files</div>
              <div className="kpi-value">{drift.unindexed_files?.length ?? 0}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Unsupported Extensions</div>
              <div className="kpi-value">{drift.unsupported_files?.length ?? 0}</div>
            </div>
          </div>

          {((drift.missing_files?.length ?? 0) > 0 ||
            (drift.changed_files?.length ?? 0) > 0 ||
            (drift.unindexed_files?.length ?? 0) > 0) && (
            <div className="log-terminal" style={{ maxHeight: 160 }}>
              {[
                ...(drift.missing_files ?? []).map((p) => `[MISSING] ${p}`),
                ...(drift.changed_files ?? []).map((p) => `[MODIFIED] ${p}`),
                ...(drift.unindexed_files ?? []).map((p) => `[UNINDEXED] ${p}`),
              ].join("\n")}
            </div>
          )}
        </section>
      )}

      {/* 4. Flagged Files (Failed / Timed Out / Needs OCR) */}
      <section className="card" style={{ marginBottom: "1rem" }}>
        <div className="card-header">
          <div>
            <h3 className="card-title">
              Flagged &amp; Problematic Files ({audit?.flagged_files.length ?? 0})
            </h3>
            <p className="card-subtitle">
              Documents flagged with extraction failures, per-file timeouts, skipped size caps, or OCR required.
            </p>
          </div>
        </div>

        {(audit?.flagged_files.length ?? 0) === 0 ? (
          <div style={{ color: "var(--text-secondary)", fontSize: "0.88rem" }}>
            Zero flagged files. Every scanned document completed cleanly.
          </div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Filename</th>
                  <th>Status</th>
                  <th>Retries</th>
                  <th>Reason / Diagnostic</th>
                  <th>Path</th>
                </tr>
              </thead>
              <tbody>
                {(audit?.flagged_files ?? []).map((f) => (
                  <tr key={f.file_id}>
                    <td>
                      <strong>{f.filename}</strong> <span className="badge">{f.ext}</span>
                    </td>
                    <td>
                      <span
                        className={`badge ${
                          f.status === "timeout" || f.status === "failed"
                            ? "badge-danger"
                            : "badge-warning"
                        }`}
                      >
                        {f.status}
                      </span>
                    </td>
                    <td>{f.retry_count}</td>
                    <td>{f.error_message ?? "—"}</td>
                    <td className="path-text">{f.path}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* 5. Recent Audit Trail */}
      <section className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">Security &amp; Operation Audit Log</h3>
            <p className="card-subtitle">
              Every permission change, approved mutation, and policy denial logged in SQLite.
            </p>
          </div>
        </div>

        {(audit?.recent_audit.length ?? 0) === 0 ? (
          <div style={{ color: "var(--text-secondary)", fontSize: "0.88rem" }}>
            No audit events recorded yet.
          </div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Timestamp (UTC)</th>
                  <th>Actor</th>
                  <th>Operation</th>
                  <th>Approval</th>
                  <th>Outcome</th>
                  <th>Source -&gt; Destination</th>
                </tr>
              </thead>
              <tbody>
                {(audit?.recent_audit ?? []).map((e) => (
                  <tr key={e.id}>
                    <td className="mono">{e.timestamp_utc}</td>
                    <td>{e.actor}</td>
                    <td className="mono">{e.operation}</td>
                    <td>
                      <span className="badge">{e.approval_status}</span>
                    </td>
                    <td>
                      <span
                        className={`badge ${
                          e.outcome === "success" ? "badge-success" : "badge-warning"
                        }`}
                      >
                        {e.outcome}
                      </span>
                    </td>
                    <td className="path-text">
                      {e.source_path}
                      {e.destination_path ? ` -> ${e.destination_path}` : ""}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
