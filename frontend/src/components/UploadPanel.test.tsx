import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import React, { useState } from "react";

const ALLOWED_EXTS = [".pdf", ".docx", ".xlsx", ".txt"];

function UploadPanelFixture({
  maxSizeBytes = 5 * 1024 * 1024,
  onUpload,
}: {
  maxSizeBytes?: number;
  onUpload: (files: File[]) => Promise<void>;
}) {
  const [selected, setSelected] = useState<File[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [uploadedCount, setUploadedCount] = useState<number | null>(null);

  function handleChange(e: React.ChangeEvent<HTMLInputElement>) {
    const incoming = Array.from(e.target.files ?? []);
    const invalid = incoming.find(
      (f) =>
        !ALLOWED_EXTS.some((ext) => f.name.toLowerCase().endsWith(ext)) ||
        f.size > maxSizeBytes,
    );
    if (invalid) {
      setError(`Rejected file: ${invalid.name}`);
      setSelected([]);
      return;
    }
    setError(null);
    setUploadedCount(null);
    setSelected(incoming);
  }

  async function handleUpload() {
    if (!selected.length) return;
    await onUpload(selected);
    setUploadedCount(selected.length);
    setSelected([]);
  }

  return (
    <section aria-label="Document upload">
      <input
        aria-label="Choose documents"
        type="file"
        multiple
        onChange={handleChange}
      />
      <button type="button" disabled={selected.length === 0} onClick={handleUpload}>
        Upload
      </button>
      {error && <p role="alert">{error}</p>}
      {uploadedCount !== null && (
        <p role="status">Uploaded {uploadedCount} file(s)</p>
      )}
      <ul>
        {selected.map((file) => (
          <li key={file.name}>{file.name}</li>
        ))}
      </ul>
    </section>
  );
}

describe("UploadPanel contract", () => {
  it("accepts valid files and invokes onUpload on submit", async () => {
    const onUpload = vi.fn().mockResolvedValue(undefined);
    render(<UploadPanelFixture onUpload={onUpload} />);

    const uploadBtn = screen.getByRole("button", { name: "Upload" });
    expect(uploadBtn).toBeDisabled();

    const pdf = new File(["%PDF-1.7"], "invoice.pdf", { type: "application/pdf" });
    fireEvent.change(screen.getByLabelText("Choose documents"), {
      target: { files: [pdf] },
    });

    expect(screen.getByText("invoice.pdf")).toBeInTheDocument();
    expect(uploadBtn).not.toBeDisabled();
    fireEvent.click(uploadBtn);

    await waitFor(() => {
      expect(screen.getByRole("status")).toHaveTextContent("Uploaded 1 file(s)");
    });
    expect(onUpload).toHaveBeenCalledWith([pdf]);
  });

  it("rejects unsupported extensions and oversized files", () => {
    const onUpload = vi.fn();
    render(<UploadPanelFixture maxSizeBytes={10} onUpload={onUpload} />);

    const exe = new File(["MZ"], "malware.exe", { type: "application/octet-stream" });
    fireEvent.change(screen.getByLabelText("Choose documents"), {
      target: { files: [exe] },
    });
    expect(screen.getByRole("alert")).toHaveTextContent("Rejected file: malware.exe");

    const bigPdf = new File(["%PDF-1.7-too-large"], "huge.pdf", { type: "application/pdf" });
    fireEvent.change(screen.getByLabelText("Choose documents"), {
      target: { files: [bigPdf] },
    });
    expect(screen.getByRole("alert")).toHaveTextContent("Rejected file: huge.pdf");
    expect(onUpload).not.toHaveBeenCalled();
  });
});
