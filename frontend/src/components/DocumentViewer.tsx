/** Document viewer with OCR bounding-box overlays and PII masking toggles. */

import React, { useMemo, useState } from "react";
import type { BoundingBox, DocumentDetail, OcrBlock, PiiCategory, PiiSpan } from "../types";

export interface DocumentViewerProps {
  document: DocumentDetail | null;
  loading?: boolean;
  canUnmaskPii?: boolean;
  initialPage?: number;
  highlightBbox?: BoundingBox | null;
}

function bboxStyle(bbox: BoundingBox): React.CSSProperties {
  const left = Math.max(0, Math.min(1, bbox.x0)) * 100;
  const top = Math.max(0, Math.min(1, bbox.y0)) * 100;
  const width = Math.max(0, Math.min(1, bbox.x1 - bbox.x0)) * 100;
  const height = Math.max(0, Math.min(1, bbox.y1 - bbox.y0)) * 100;
  return {
    position: "absolute",
    left: `${left}%`,
    top: `${top}%`,
    width: `${width}%`,
    height: `${height}%`,
  };
}

export const DocumentViewer: React.FC<DocumentViewerProps> = ({
  document,
  loading = false,
  canUnmaskPii = false,
  initialPage = 1,
  highlightBbox = null,
}) => {
  const [page, setPage] = useState(initialPage);
  const [zoom, setZoom] = useState(1);
  const [showBboxes, setShowBboxes] = useState(true);
  const [showPiiOverlays, setShowPiiOverlays] = useState(true);
  const [unmaskedCategories, setUnmaskedCategories] = useState<Set<PiiCategory>>(new Set());
  const [selectedBlockId, setSelectedBlockId] = useState<string | null>(null);

  const pageBlocks = useMemo<OcrBlock[]>(
    () => (document ? document.blocks.filter((block) => block.page === page) : []),
    [document, page],
  );

  const pagePii = useMemo<PiiSpan[]>(
    () => (document ? document.piiSpans.filter((span) => span.page === page) : []),
    [document, page],
  );

  const piiCategories = useMemo<PiiCategory[]>(() => {
    if (!document) return [];
    return Array.from(new Set(document.piiSpans.map((span) => span.category))).sort();
  }, [document]);

  const toggleCategoryMask = (category: PiiCategory) => {
    if (!canUnmaskPii) return;
    setUnmaskedCategories((prev) => {
      const next = new Set(prev);
      if (next.has(category)) {
        next.delete(category);
      } else {
        next.add(category);
      }
      return next;
    });
  };

  if (loading) {
    return (
      <section className="edi-panel" aria-busy="true">
        <p>Loading document preview...</p>
      </section>
    );
  }

  if (!document) {
    return (
      <section className="edi-panel edi-empty">
        <p>Select a document from the ingestion table to inspect OCR blocks and PII spans.</p>
      </section>
    );
  }

  const maxPage = Math.max(1, document.pageCount);
  const activeBlock = pageBlocks.find((b) => b.id === selectedBlockId) ?? null;

  return (
    <section aria-label="Document viewer" className="edi-viewer">
      <header className="edi-viewer-toolbar">
        <div>
          <h2>{document.title}</h2>
          <span className="edi-muted">
            {document.filename} · OCR quality {(document.ocrQualityScore * 100).toFixed(1)}% ·{" "}
            {document.classification.toUpperCase()}
          </span>
        </div>

        <div className="edi-toolbar-controls">
          <button
            type="button"
            disabled={page <= 1}
            onClick={() => setPage((p) => Math.max(1, p - 1))}
          >
            Prev
          </button>
          <span>
            Page {page} / {maxPage}
          </span>
          <button
            type="button"
            disabled={page >= maxPage}
            onClick={() => setPage((p) => Math.min(maxPage, p + 1))}
          >
            Next
          </button>

          <button type="button" onClick={() => setZoom((z) => Math.max(0.5, z - 0.15))}>
            -
          </button>
          <span>{Math.round(zoom * 100)}%</span>
          <button type="button" onClick={() => setZoom((z) => Math.min(2.2, z + 0.15))}>
            +
          </button>

          <label>
            <input
              type="checkbox"
              checked={showBboxes}
              onChange={(e) => setShowBboxes(e.target.checked)}
            />
            Layout boxes
          </label>
          <label>
            <input
              type="checkbox"
              checked={showPiiOverlays}
              onChange={(e) => setShowPiiOverlays(e.target.checked)}
            />
            PII overlays
          </label>
        </div>
      </header>

      <div className="edi-viewer-body">
        <div className="edi-page-stage" style={{ transform: `scale(${zoom})`, transformOrigin: "top left" }}>
          <div className="edi-page-canvas" aria-label={`Page ${page} canvas`}>
            {showBboxes &&
              pageBlocks.map((block) => (
                <button
                  key={block.id}
                  type="button"
                  style={bboxStyle(block.bbox)}
                  className={`edi-bbox edi-bbox-${block.blockType} ${selectedBlockId === block.id ? "is-active" : ""}`}
                  title={`${block.blockType} (${(block.confidence * 100).toFixed(0)}%)`}
                  onClick={() => setSelectedBlockId(block.id)}
                >
                  <span className="edi-sr-only">{block.text}</span>
                </button>
              ))}

            {showPiiOverlays &&
              pagePii.map((span) => {
                const isUnmasked = canUnmaskPii && unmaskedCategories.has(span.category);
                return (
                  <div
                    key={span.id}
                    style={bboxStyle(span.bbox)}
                    className={`edi-pii-box ${isUnmasked ? "is-unmasked" : "is-masked"}`}
                    title={`${span.category}: ${isUnmasked ? span.rawPreview : span.maskedValue}`}
                  >
                    <span>{isUnmasked ? span.rawPreview : span.maskedValue}</span>
                  </div>
                );
              })}

            {highlightBbox && (
              <div style={bboxStyle(highlightBbox)} className="edi-citation-highlight" aria-hidden="true" />
            )}
          </div>
        </div>

        <aside className="edi-viewer-sidebar">
          <div>
            <h3>PII Redaction Controls</h3>
            {!canUnmaskPii && (
              <p className="edi-muted">Unmasking requires elevated analyst or admin permissions.</p>
            )}
            {piiCategories.length === 0 ? (
              <p className="edi-muted">No PII spans detected in this document.</p>
            ) : (
              <ul className="edi-pii-list">
                {piiCategories.map((category) => {
                  const count = document.piiSpans.filter((s) => s.category === category).length;
                  const unmasked = unmaskedCategories.has(category);
                  return (
                    <li key={category}>
                      <label>
                        <input
                          type="checkbox"
                          disabled={!canUnmaskPii}
                          checked={unmasked}
                          onChange={() => toggleCategoryMask(category)}
                        />
                        {category} ({count})
                      </label>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>

          <div>
            <h3>Selected Block</h3>
            {activeBlock ? (
              <div className="edi-block-detail">
                <p>
                  <strong>Type:</strong> {activeBlock.blockType} ·{" "}
                  <strong>Confidence:</strong> {(activeBlock.confidence * 100).toFixed(1)}%
                </p>
                <pre>{activeBlock.text}</pre>
              </div>
            ) : (
              <p className="edi-muted">Click any OCR bounding box on the page to inspect text.</p>
            )}
          </div>

          <div>
            <h3>Extracted Fields</h3>
            <dl className="edi-kv-list">
              {Object.entries(document.extractedFields).map(([key, value]) => (
                <React.Fragment key={key}>
                  <dt>{key}</dt>
                  <dd>{value === null ? "—" : String(value)}</dd>
                </React.Fragment>
              ))}
            </dl>
          </div>
        </aside>
      </div>
    </section>
  );
};
