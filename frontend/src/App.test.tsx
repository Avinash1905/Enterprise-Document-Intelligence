/** Component tests for the Enterprise Document Intelligence App shell. */

import React from "react";
import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import App from "./App";

vi.mock("./api", () => ({
  defaultApiClient: {
    listDocuments: vi.fn().mockResolvedValue({ items: [], total: 0, page: 1, page_size: 20 }),
    listAuditLogs: vi.fn().mockResolvedValue({ items: [], total: 0, page: 1, page_size: 100 }),
    search: vi.fn().mockResolvedValue({ results: [], facets: {}, total: 0 }),
    askRag: vi.fn().mockResolvedValue({ answer: "Sample grounded answer.", citations: [] }),
  },
}));

describe("App", () => {
  it("renders header title and primary navigation tabs", () => {
    render(<App />);
    expect(screen.getByRole("heading", { name: /Enterprise Document Intelligence/i })).toBeTruthy();

    const nav = screen.getByRole("navigation", { name: /Primary navigation/i });
    expect(nav).toBeTruthy();

    for (const label of ["Ingestion", "Viewer", "Hybrid Search", "RAG Chat", "Audit Log"]) {
      expect(screen.getByRole("button", { name: label })).toBeTruthy();
    }
  });

  it("marks the active tab with aria-current and switches views", async () => {
    render(<App />);

    const ingestionBtn = screen.getByRole("button", { name: "Ingestion" });
    expect(ingestionBtn.getAttribute("aria-current")).toBe("page");

    const auditBtn = screen.getByRole("button", { name: "Audit Log" });
    fireEvent.click(auditBtn);

    await waitFor(() => {
      expect(auditBtn.getAttribute("aria-current")).toBe("page");
    });
    expect(ingestionBtn.getAttribute("aria-current")).toBeNull();
  });

  it("switches to Hybrid Search and RAG Chat tabs cleanly", () => {
    render(<App />);

    const searchBtn = screen.getByRole("button", { name: "Hybrid Search" });
    fireEvent.click(searchBtn);
    expect(searchBtn.getAttribute("aria-current")).toBe("page");

    const chatBtn = screen.getByRole("button", { name: "RAG Chat" });
    fireEvent.click(chatBtn);
    expect(chatBtn.getAttribute("aria-current")).toBe("page");
  });
});
