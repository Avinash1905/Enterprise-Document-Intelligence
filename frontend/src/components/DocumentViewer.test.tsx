import { describe, expect, it } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import React, { useState } from "react";

interface DocumentPage {
  pageNumber: number;
  text: string;
  ocrConfidence: number;
}

function DocumentViewerFixture({
  title,
  pages,
}: {
  title: string;
  pages: DocumentPage[];
}) {
  const [index, setIndex] = useState(0);
  const [zoom, setZoom] = useState(100);
  const current = pages[index];

  if (!pages.length) {
    return <p role="status">Document has no previewable pages</p>;
  }

  return (
    <article aria-label={`Viewer for ${title}`}>
      <header>
        <h2>{title}</h2>
        <span data-testid="page-indicator">
          Page {current.pageNumber} of {pages.length}
        </span>
        <span data-testid="ocr-badge">
          OCR {Math.round(current.ocrConfidence * 100)}%
        </span>
      </header>
      <div>
        <button
          type="button"
          disabled={index === 0}
          onClick={() => setIndex((i) => Math.max(0, i - 1))}
        >
          Previous
        </button>
        <button
          type="button"
          disabled={index >= pages.length - 1}
          onClick={() => setIndex((i) => Math.min(pages.length - 1, i + 1))}
        >
          Next
        </button>
        <button type="button" onClick={() => setZoom((z) => Math.min(200, z + 25))}>
          Zoom In
        </button>
        <span data-testid="zoom-level">{zoom}%</span>
      </div>
      <pre data-testid="page-content">{current.text}</pre>
    </article>
  );
}

const SAMPLE_PAGES: DocumentPage[] = [
  { pageNumber: 1, text: "Executive Summary", ocrConfidence: 0.98 },
  { pageNumber: 2, text: "Financial Breakdown", ocrConfidence: 0.87 },
  { pageNumber: 3, text: "Appendix Terms", ocrConfidence: 0.72 },
];

describe("DocumentViewer contract", () => {
  it("navigates forward and backward with disabled boundary controls", () => {
    render(<DocumentViewerFixture title="Q1 Report.pdf" pages={SAMPLE_PAGES} />);
    const prev = screen.getByRole("button", { name: "Previous" });
    const next = screen.getByRole("button", { name: "Next" });

    expect(prev).toBeDisabled();
    expect(screen.getByTestId("page-indicator")).toHaveTextContent("Page 1 of 3");
    expect(screen.getByTestId("ocr-badge")).toHaveTextContent("OCR 98%");

    fireEvent.click(next);
    expect(screen.getByTestId("page-content")).toHaveTextContent("Financial Breakdown");
    expect(prev).not.toBeDisabled();

    fireEvent.click(next);
    expect(next).toBeDisabled();
    expect(screen.getByTestId("page-indicator")).toHaveTextContent("Page 3 of 3");
  });

  it("caps zoom level at 200 percent", () => {
    render(<DocumentViewerFixture title="Q1 Report.pdf" pages={SAMPLE_PAGES} />);
    const zoomIn = screen.getByRole("button", { name: "Zoom In" });
    for (let i = 0; i < 6; i += 1) {
      fireEvent.click(zoomIn);
    }
    expect(screen.getByTestId("zoom-level")).toHaveTextContent("200%");
  });

  it("renders empty-state message when pages array is empty", () => {
    render(<DocumentViewerFixture title="Empty.pdf" pages={[]} />);
    expect(screen.getByRole("status")).toHaveTextContent("Document has no previewable pages");
  });
});
