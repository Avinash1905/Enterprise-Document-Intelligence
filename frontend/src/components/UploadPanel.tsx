/** Drag-and-drop document upload queue and ingestion status panel. */

import React, { useMemo, useRef, useState } from "react";
import type {
  DocumentStatus,
  DocumentSummary,
  SecurityClassification,
  UploadJob,
} from "../types";

export interface UploadPanelProps {
  documents: DocumentSummary[];
  uploads: UploadJob[];
  loading: boolean;
  statusFilter?: DocumentStatus;
  selectedId: string | null;
  onFilterChange: (status?: DocumentStatus) => void;
  onSelectDocument: (documentId: string) => void;
  onDeleteDocument: (documentId: string) => Promise<void>;
  onUploadFiles: (
    files: File[],
    tags: string[],
    classification: SecurityClassification,
  ) => Promise<void>;
  onClearUploads: () => void;
  onRefresh: () => Promise<void>;
}

const MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024;
const ALLOWED_EXTENSIONS = [".pdf", ".docx", ".xlsx", ".csv", ".png", ".jpg", ".jpeg", ".tiff", ".txt", ".md"];

const STATUS_LABELS: Record<DocumentStatus, string> = {
  queued: "Queued",
  ingesting: "Ingesting",
  ocr_processing: "OCR",
  parsing: "Parsing",
  indexing: "Indexing",
  ready: "Ready",
  failed: "Failed",
};

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function validateFile(file: File): string | null {
  const lower = file.name.toLowerCase();
  const hasAllowedExt = ALLOWED_EXTENSIONS.some((ext) => lower.endsWith(ext));
  if (!hasAllowedExt) {
    return `${file.name}: unsupported extension`;
  }
  if (file.size === 0) {
    return `${file.name}: file is empty`;
  }
  if (file.size > MAX_FILE_SIZE_BYTES) {
    return `${file.name}: exceeds 50 MB limit`;
  }
  return null;
}

export const UploadPanel: React.FC<UploadPanelProps> = ({
  documents,
  uploads,
  loading,
  statusFilter,
  selectedId,
  onFilterChange,
  onSelectDocument,
  onDeleteDocument,
  onUploadFiles,
  onClearUploads,
  onRefresh,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [classification, setClassification] = useState<SecurityClassification>("internal");
  const [tagsInput, setTagsInput] = useState("");
  const [validationErrors, setValidationErrors] = useState<string[]>([]);

  const statusCounts = useMemo(() => {
    const counts: Partial<Record<DocumentStatus, number>> = {};
    for (const doc of documents) {
      counts[doc.status] = (counts[doc.status] ?? 0) + 1;
    }
    return counts;
  }, [documents]);

  const handleFiles = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    const valid: File[] = [];
    const errors: string[] = [];
    for (const file of Array.from(fileList)) {
      const err = validateFile(file);
      if (err) {
        errors.push(err);
      } else {
        valid.push(file);
      }
    }
    setValidationErrors(errors);
    if (valid.length === 0) return;

    const tags = tagsInput
      .split(",")
      .map((tag) => tag.trim())
      .filter(Boolean);
    await onUploadFiles(valid, tags, classification);
  };

  return (
    <section aria-label="Document upload and ingestion" className="edi-panel">
      <header className="edi-panel-header">
        <div>
          <h2>Document Ingestion</h2>
          <p className="edi-muted">Upload PDFs, Office files, spreadsheets, or scanned images.</p>
        </div>
        <button type="button" onClick={() => void onRefresh()} disabled={loading}>
          {loading ? "Refreshing..." : "Refresh"}
        </button>
      </header>

      <div className="edi-upload-controls">
        <label>
          Classification{" "}
          <select
            value={classification}
            onChange={(e) => setClassification(e.target.value as SecurityClassification)}
          >
            <option value="public">Public</option>
            <option value="internal">Internal</option>
            <option value="confidential">Confidential</option>
            <option value="restricted">Restricted</option>
          </select>
        </label>
        <label>
          Tags{" "}
          <input
            type="text"
            placeholder="invoice, q4, finance"
            value={tagsInput}
            onChange={(e) => setTagsInput(e.target.value)}
          />
        </label>
      </div>

      <div
        role="button"
        tabIndex={0}
        className={`edi-dropzone ${dragging ? "is-dragging" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          void handleFiles(e.dataTransfer.files);
        }}
        onClick={() => inputRef.current?.click()}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            inputRef.current?.click();
          }
        }}
      >
        <input
          ref={inputRef}
          type="file"
          multiple
          hidden
          accept={ALLOWED_EXTENSIONS.join(",")}
          onChange={(e) => void handleFiles(e.target.files)}
        />
        <p>Drop files here or click to browse</p>
        <span className="edi-muted">Max 50 MB per file · Supported: PDF, DOCX, XLSX, CSV, PNG, JPG, TIFF, TXT</span>
      </div>

      {validationErrors.length > 0 && (
        <ul role="alert" className="edi-error-list">
          {validationErrors.map((err) => (
            <li key={err}>{err}</li>
          ))}
        </ul>
      )}

      {uploads.length > 0 && (
        <div className="edi-queue">
          <div className="edi-queue-header">
            <h3>Upload Queue ({uploads.length})</h3>
            <button type="button" onClick={onClearUploads}>
              Clear finished
            </button>
          </div>
          <ul>
            {uploads.map((job) => (
              <li key={job.localId} className={`edi-queue-item status-${job.status}`}>
                <span>{job.file.name}</span>
                <span>{formatBytes(job.file.size)}</span>
                <progress value={job.progress} max={100} />
                <span className="edi-badge">{job.status}</span>
                {job.error && <span className="edi-error-text">{job.error}</span>}
              </li>
            ))}
          </ul>
        </div>
      )}

      <div className="edi-status-filters" role="tablist" aria-label="Filter by ingestion status">
        <button
          type="button"
          className={!statusFilter ? "active" : ""}
          onClick={() => onFilterChange(undefined)}
        >
          All ({documents.length})
        </button>
        {(Object.keys(STATUS_LABELS) as DocumentStatus[]).map((status) => (
          <button
            key={status}
            type="button"
            className={statusFilter === status ? "active" : ""}
            onClick={() => onFilterChange(status)}
          >
            {STATUS_LABELS[status]} ({statusCounts[status] ?? 0})
          </button>
        ))}
      </div>

      <table className="edi-table">
        <thead>
          <tr>
            <th>Title</th>
            <th>Type</th>
            <th>Status</th>
            <th>Classification</th>
            <th>Size</th>
            <th>Chunks</th>
            <th>PII</th>
            <th aria-label="Actions" />
          </tr>
        </thead>
        <tbody>
          {documents.length === 0 ? (
            <tr>
              <td colSpan={8} className="edi-empty">
                No documents match the selected filter.
              </td>
            </tr>
          ) : (
            documents.map((doc) => (
              <tr
                key={doc.id}
                className={selectedId === doc.id ? "is-selected" : ""}
                onClick={() => onSelectDocument(doc.id)}
              >
                <td>{doc.title || doc.filename}</td>
                <td>{doc.kind.toUpperCase()}</td>
                <td>
                  <span className={`edi-badge status-${doc.status}`}>
                    {STATUS_LABELS[doc.status]}
                  </span>
                </td>
                <td>{doc.classification}</td>
                <td>{formatBytes(doc.sizeBytes)}</td>
                <td>{doc.chunkCount}</td>
                <td>{doc.piiCount}</td>
                <td>
                  <button
                    type="button"
                    aria-label={`Delete ${doc.title}`}
                    onClick={(e) => {
                      e.stopPropagation();
                      void onDeleteDocument(doc.id);
                    }}
                  >
                    Delete
                  </button>
                </td>
              </tr>
            ))
          )}
        </tbody>
      </table>
    </section>
  );
};
