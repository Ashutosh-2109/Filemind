import { ExternalLink, FileText, X } from "lucide-react";
import type { FilePreviewOut } from "../types/api";

interface PreviewModalProps {
  preview: FilePreviewOut | null;
  loading: boolean;
  error: string | null;
  onClose: () => void;
  onOpenDocument: (path: string, sectionLabel?: string | null) => void;
}

export function PreviewModal({
  preview,
  loading,
  error,
  onClose,
  onOpenDocument,
}: PreviewModalProps) {
  if (!loading && !error && !preview) return null;

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Document Preview">
      <div className="modal-card">
        <div className="modal-header">
          <div>
            <div className="row-gap">
              <FileText size={18} />
              <strong>{preview?.filename ?? "Loading preview..."}</strong>
              {preview?.section_label && (
                <span className="badge badge-accent">{preview.section_label}</span>
              )}
              {preview?.truncated && <span className="badge badge-warning">Truncated</span>}
            </div>
            {preview?.path && <div className="path-text">{preview.path}</div>}
          </div>

          <div className="row-gap">
            {preview && (
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={() => onOpenDocument(preview.path, preview.section_label)}
              >
                <ExternalLink size={14} />
                <span>Open in OS App</span>
              </button>
            )}
            <button type="button" className="btn btn-sm" onClick={onClose} aria-label="Close preview">
              <X size={16} />
            </button>
          </div>
        </div>

        <div className="modal-body">
          {loading && <div>Extracting matching text preview...</div>}
          {error && <div className="alert alert-danger">{error}</div>}
          {preview && <pre className="preview-content">{preview.content || "(No text content)"}</pre>}
        </div>
      </div>
    </div>
  );
}
