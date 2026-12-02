import { useEffect, useMemo, useState } from "react";
import {
  CheckSquare,
  ExternalLink,
  Eye,
  FilePlus2,
  Layers,
  RefreshCw,
  Sparkles,
  X,
} from "lucide-react";
import { api } from "../api/client";
import type {
  CombineExecuteResponse,
  CombinePreviewResponse,
  HealthResponse,
  TopicFileOut,
  TopicListResponse,
} from "../types/api";
import { formatBytes, formatMtime } from "../utils/format";

interface TopicOrganizationViewProps {
  health: HealthResponse | null;
  onPreviewFile: (path: string) => void;
  onOpenDocument: (path: string) => void;
  onOpenSettings: () => void;
}

export function TopicOrganizationView({
  health,
  onPreviewFile,
  onOpenDocument,
  onOpenSettings,
}: TopicOrganizationViewProps) {
  const [topics, setTopics] = useState<TopicListResponse | null>(null);
  const [method, setMethod] = useState<"auto" | "hdbscan" | "kmeans" | "agglomerative">("auto");
  const [nClusters, setNClusters] = useState("");
  const [useLlmNaming, setUseLlmNaming] = useState(true);
  const [discovering, setDiscovering] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // User-selected grouping & combine workflow (kept strictly separate from discovery!)
  const [selectedIds, setSelectedIds] = useState<number[]>([]);
  const [destFolder, setDestFolder] = useState("");
  const [destFilename, setDestFilename] = useState("combined_topic_notes");
  const [outputFormat, setOutputFormat] = useState<"md" | "docx" | "txt" | "pdf">("md");
  const [docTitle, setDocTitle] = useState("Combined Topic Notes");
  const [overwrite, setOverwrite] = useState(false);

  const [manifest, setManifest] = useState<CombinePreviewResponse | null>(null);
  const [confirmCombine, setConfirmCombine] = useState(false);
  const [combining, setCombining] = useState(false);
  const [combineResult, setCombineResult] = useState<CombineExecuteResponse | null>(null);

  useEffect(() => {
    api
      .getTopics()
      .then((res) => setTopics(res))
      .catch(() => {
        // Ignore initial load if empty
      });
  }, []);

  useEffect(() => {
    if (!destFolder && health && health.approved_roots.length > 0) {
      setDestFolder(health.approved_roots[0]);
    }
  }, [health, destFolder]);

  const fileLookup = useMemo(() => {
    const map = new Map<number, TopicFileOut>();
    for (const col of topics?.collections ?? []) {
      for (const f of col.files) map.set(f.file_id, f);
    }
    for (const f of topics?.unclustered_files ?? []) map.set(f.file_id, f);
    return map;
  }, [topics]);

  const resolvedDestPath = useMemo(() => {
    const dir = destFolder.trim().replace(/[\\/]+$/, "");
    const rawName = destFilename.trim() || "combined_topic_notes";
    const expectedExt = `.${outputFormat}`;
    const finalName = rawName.toLowerCase().endsWith(expectedExt)
      ? rawName
      : `${rawName}${expectedExt}`;
    return dir ? `${dir}\\${finalName}` : finalName;
  }, [destFolder, destFilename, outputFormat]);

  const canCombine =
    health !== null && !health.read_only && health.write_scopes.allow_combine;

  async function handleDiscover() {
    setDiscovering(true);
    setError(null);
    setManifest(null);
    setCombineResult(null);
    try {
      const parsedClusters = nClusters.trim() ? Number(nClusters) : null;
      const res = await api.discoverTopics({
        method,
        n_clusters: parsedClusters && !Number.isNaN(parsedClusters) ? parsedClusters : null,
        use_llm_naming: useLlmNaming,
      });
      setTopics(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setDiscovering(false);
    }
  }

  function toggleFile(fileId: number) {
    setManifest(null);
    setConfirmCombine(false);
    setCombineResult(null);
    setSelectedIds((prev) =>
      prev.includes(fileId) ? prev.filter((id) => id !== fileId) : [...prev, fileId],
    );
  }

  function selectGroup(files: TopicFileOut[]) {
    setManifest(null);
    setConfirmCombine(false);
    setCombineResult(null);
    const ids = files.map((f) => f.file_id);
    setSelectedIds((prev) => Array.from(new Set([...prev, ...ids])));
  }

  async function handlePreviewManifest() {
    if (selectedIds.length === 0) return;
    setCombining(true);
    setError(null);
    setCombineResult(null);
    try {
      const prev = await api.previewCombineTopics({
        file_ids: selectedIds,
        destination_path: resolvedDestPath,
        output_format: outputFormat,
      });
      setManifest(prev);
      setConfirmCombine(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setCombining(false);
    }
  }

  async function handleExecuteCombine() {
    if (selectedIds.length === 0 || !confirmCombine) return;
    setCombining(true);
    setError(null);
    try {
      const res = await api.executeCombineTopics({
        file_ids: selectedIds,
        destination_path: resolvedDestPath,
        output_format: outputFormat,
        title: docTitle.trim() || "Combined Topic Notes",
        overwrite,
        confirm: true,
      });
      setCombineResult(res);
      setManifest(null);
      setConfirmCombine(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setCombining(false);
    }
  }

  return (
    <div>
      <div className="card" style={{ marginBottom: "1rem" }}>
        <div className="card-header">
          <div>
            <h2 className="card-title">Topic Organization &amp; User-Controlled Grouping</h2>
            <p className="card-subtitle">
              Clustering suggests related topic groups without modifying, moving, or combining
              originals. Select specific files below to combine only after explicit confirmation.
            </p>
          </div>

          <button
            type="button"
            className="btn btn-primary"
            disabled={discovering}
            onClick={() => void handleDiscover()}
          >
            <Sparkles size={14} />
            <span>{discovering ? "Clustering..." : "Discover Topics"}</span>
          </button>
        </div>

        <div className="form-grid">
          <div>
            <label className="field-label" htmlFor="topic-method">
              Clustering Algorithm
            </label>
            <select
              id="topic-method"
              className="select"
              value={method}
              onChange={(e) =>
                setMethod(e.target.value as "auto" | "hdbscan" | "kmeans" | "agglomerative")
              }
            >
              <option value="auto">Auto (HDBSCAN + KMeans Fallback)</option>
              <option value="hdbscan">HDBSCAN (Density-Based)</option>
              <option value="kmeans">KMeans (Balanced Partitions)</option>
              <option value="agglomerative">Agglomerative Hierarchical</option>
            </select>
          </div>
          <div>
            <label className="field-label" htmlFor="topic-n-clusters">
              Target Topics (optional)
            </label>
            <input
              id="topic-n-clusters"
              type="number"
              min={2}
              max={50}
              className="input"
              placeholder="Auto"
              value={nClusters}
              onChange={(e) => setNClusters(e.target.value)}
            />
          </div>
          <div style={{ display: "flex", alignItems: "flex-end", paddingBottom: "0.35rem" }}>
            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={useLlmNaming}
                onChange={(e) => setUseLlmNaming(e.target.checked)}
              />
              <span>Suggest topic labels with Local Ollama LLM</span>
            </label>
          </div>
          <div style={{ display: "flex", alignItems: "flex-end", justifyContent: "flex-end" }}>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() =>
                api.getTopics().then(setTopics).catch((err) => setError(String(err)))
              }
            >
              <RefreshCw size={13} />
              <span>Reload Cached Topics</span>
            </button>
          </div>
        </div>
      </div>

      {error && <div className="alert alert-danger">{error}</div>}

      <div className="two-col">
        {/* Left column: Suggested Topic Groups */}
        <div style={{ display: "flex", flexDirection: "column", gap: "0.9rem" }}>
          {(topics?.collections ?? []).length === 0 ? (
            <div className="card">
              <div style={{ color: "var(--text-secondary)", fontSize: "0.92rem" }}>
                Click <strong>Discover Topics</strong> above to cluster your indexed documents by
                semantic topic (e.g., Machine Learning, DBMS, Generative AI, Statistics).
              </div>
            </div>
          ) : (
            (topics?.collections ?? []).map((col) => (
              <section key={col.topic_id} className="card">
                <div className="card-header">
                  <div>
                    <div className="row-gap">
                      <Layers size={16} />
                      <strong>{col.name}</strong>
                      <span className="badge badge-accent">{col.doc_count} docs</span>
                      <span className="badge">{col.method}</span>
                    </div>
                    {col.keywords.length > 0 && (
                      <div className="row-gap" style={{ marginTop: "0.45rem" }}>
                        {col.keywords.map((kw) => (
                          <span key={kw} className="badge">
                            {kw}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => selectGroup(col.files)}
                  >
                    <CheckSquare size={13} />
                    <span>Select Group</span>
                  </button>
                </div>

                <div style={{ display: "flex", flexDirection: "column", gap: "0.45rem" }}>
                  {col.files.map((f) => {
                    const checked = selectedIds.includes(f.file_id);
                    return (
                      <div
                        key={f.file_id}
                        style={{
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "space-between",
                          gap: "0.5rem",
                          padding: "0.45rem 0.6rem",
                          borderRadius: "8px",
                          border: "1px solid var(--border)",
                          background: checked ? "var(--accent-soft)" : "var(--bg-muted)",
                        }}
                      >
                        <label className="checkbox-row" style={{ flex: 1, minWidth: 0 }}>
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={() => toggleFile(f.file_id)}
                          />
                          <div style={{ minWidth: 0 }}>
                            <div style={{ fontWeight: 600, fontSize: "0.86rem" }}>{f.filename}</div>
                            <div className="path-text">{f.path}</div>
                            <div style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
                              {formatBytes(f.size_bytes)} · Modified {formatMtime(null, f.mtime_ns)}
                            </div>
                          </div>
                        </label>
                        <div className="row-gap">
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => onPreviewFile(f.path)}
                          >
                            <Eye size={13} />
                          </button>
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => onOpenDocument(f.path)}
                          >
                            <ExternalLink size={13} />
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </section>
            ))
          )}

          {(topics?.unclustered_files ?? []).length > 0 && (
            <section className="card">
              <div className="card-header">
                <strong>Unclustered / Standalone Files ({topics?.unclustered_files.length})</strong>
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: "0.4rem" }}>
                {(topics?.unclustered_files ?? []).map((f) => (
                  <label key={f.file_id} className="checkbox-row">
                    <input
                      type="checkbox"
                      checked={selectedIds.includes(f.file_id)}
                      onChange={() => toggleFile(f.file_id)}
                    />
                    <span>{f.filename}</span>
                    <span className="path-text">{f.path}</span>
                  </label>
                ))}
              </div>
            </section>
          )}
        </div>

        {/* Right column: User-Selected Document Combiner */}
        <aside className="card" style={{ position: "sticky", top: 82 }}>
          <div className="card-header">
            <div>
              <div className="row-gap">
                <FilePlus2 size={17} />
                <h3 className="card-title">Combine Selected Documents</h3>
              </div>
              <p className="card-subtitle">
                Originals stay untouched. Output is created only after preview &amp; confirmation.
              </p>
            </div>
            {selectedIds.length > 0 && (
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  setSelectedIds([]);
                  setManifest(null);
                  setConfirmCombine(false);
                }}
              >
                Clear ({selectedIds.length})
              </button>
            )}
          </div>

          {!canCombine && (
            <div className="alert alert-warning">
              <span>
                Creating a combined file requires session Write Mode with{" "}
                <strong>Combine Selected Docs</strong> enabled.
              </span>
              <button type="button" className="btn btn-sm" onClick={onOpenSettings}>
                Enable Scope
              </button>
            </div>
          )}

          <div style={{ marginBottom: "0.85rem" }}>
            <div className="field-label">Manually Selected Files ({selectedIds.length})</div>
            {selectedIds.length === 0 ? (
              <div style={{ fontSize: "0.82rem", color: "var(--text-muted)" }}>
                Check files from one or more topic groups on the left to build a combined document.
              </div>
            ) : (
              <div style={{ display: "flex", flexWrap: "wrap", gap: "0.35rem" }}>
                {selectedIds.map((id) => {
                  const f = fileLookup.get(id);
                  return (
                    <span key={id} className="badge badge-accent">
                      <span>{f?.filename ?? `File #${id}`}</span>
                      <button
                        type="button"
                        style={{ border: 0, background: "transparent", padding: 0, display: "inline-flex" }}
                        onClick={() => toggleFile(id)}
                        aria-label={`Remove ${f?.filename ?? id}`}
                      >
                        <X size={12} />
                      </button>
                    </span>
                  );
                })}
              </div>
            )}
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: "0.7rem", marginBottom: "0.9rem" }}>
            <div>
              <label className="field-label" htmlFor="combine-folder">
                Destination Folder (inside approved roots)
              </label>
              <input
                id="combine-folder"
                type="text"
                className="input"
                value={destFolder}
                onChange={(e) => {
                  setDestFolder(e.target.value);
                  setManifest(null);
                }}
                placeholder="Approved root folder path"
              />
            </div>

            <div className="form-grid">
              <div>
                <label className="field-label" htmlFor="combine-filename">
                  Output Filename
                </label>
                <input
                  id="combine-filename"
                  type="text"
                  className="input"
                  value={destFilename}
                  onChange={(e) => {
                    setDestFilename(e.target.value);
                    setManifest(null);
                  }}
                />
              </div>
              <div>
                <label className="field-label" htmlFor="combine-format">
                  Output Format
                </label>
                <select
                  id="combine-format"
                  className="select"
                  value={outputFormat}
                  onChange={(e) => {
                    setOutputFormat(e.target.value as "md" | "docx" | "txt" | "pdf");
                    setManifest(null);
                  }}
                >
                  <option value="md">Markdown (.md)</option>
                  <option value="docx">Word Document (.docx)</option>
                  <option value="txt">Plain Text (.txt)</option>
                  <option value="pdf">PDF Document (.pdf)</option>
                </select>
              </div>
            </div>

            <div>
              <label className="field-label" htmlFor="combine-title">
                Combined Document Title
              </label>
              <input
                id="combine-title"
                type="text"
                className="input"
                value={docTitle}
                onChange={(e) => setDocTitle(e.target.value)}
              />
            </div>

            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={overwrite}
                onChange={(e) => setOverwrite(e.target.checked)}
              />
              <span>Allow overwriting destination file if it already exists</span>
            </label>

            <div className="path-text">Target Path: {resolvedDestPath}</div>
          </div>

          <button
            type="button"
            className="btn"
            style={{ width: "100%", marginBottom: "0.75rem" }}
            disabled={combining || selectedIds.length === 0 || !destFolder.trim()}
            onClick={() => void handlePreviewManifest()}
          >
            {combining ? "Preparing Manifest..." : "Step 1: Preview Combined Destination & Sources"}
          </button>

          {manifest && (
            <div
              style={{
                background: "var(--bg-muted)",
                border: "1px solid var(--border-strong)",
                borderRadius: "8px",
                padding: "0.75rem",
                marginBottom: "0.75rem",
                fontSize: "0.82rem",
              }}
            >
              <div>
                <strong>Manifest Ready:</strong> {manifest.source_files.length} source files -&gt;{" "}
                <span className="badge badge-accent">{manifest.output_format.toUpperCase()}</span>
              </div>
              <div className="path-text" style={{ margin: "0.3rem 0" }}>
                {manifest.destination_path}
              </div>
              {manifest.destination_exists && !overwrite && (
                <div className="alert alert-danger" style={{ marginTop: "0.5rem", marginBottom: "0.5rem" }}>
                  Destination file already exists! Enable overwrite or choose another filename.
                </div>
              )}

              <label className="checkbox-row" style={{ margin: "0.6rem 0" }}>
                <input
                  type="checkbox"
                  checked={confirmCombine}
                  onChange={(e) => setConfirmCombine(e.target.checked)}
                />
                <strong>
                  Confirm creating combined file (original source files will NOT be modified)
                </strong>
              </label>

              <button
                type="button"
                className="btn btn-primary"
                style={{ width: "100%" }}
                disabled={
                  combining ||
                  !confirmCombine ||
                  !canCombine ||
                  (manifest.destination_exists && !overwrite)
                }
                onClick={() => void handleExecuteCombine()}
              >
                Step 2: Confirm &amp; Generate Combined Document
              </button>
            </div>
          )}

          {combineResult && (
            <div className="alert alert-success" style={{ marginBottom: 0 }}>
              <div>
                <strong>Combined document created!</strong> {combineResult.files_combined} files -&gt;{" "}
                {formatBytes(combineResult.bytes_written)}
                <div className="path-text">{combineResult.destination_path}</div>
                <div className="row-gap" style={{ marginTop: "0.45rem" }}>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => onPreviewFile(combineResult.destination_path)}
                  >
                    <Eye size={13} />
                    <span>Preview Output</span>
                  </button>
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    onClick={() => onOpenDocument(combineResult.destination_path)}
                  >
                    <ExternalLink size={13} />
                    <span>Open Output</span>
                  </button>
                </div>
              </div>
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}
