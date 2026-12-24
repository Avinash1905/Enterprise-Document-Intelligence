import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import React, { useState } from "react";

interface SearchHit {
  docId: string;
  title: string;
  snippet: string;
  score: number;
  mode: "hybrid" | "bm25" | "vector";
}

function SearchConsoleFixture({
  onSearch,
}: {
  onSearch: (query: string, mode: "hybrid" | "bm25" | "vector") => Promise<SearchHit[]>;
}) {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<"hybrid" | "bm25" | "vector">("hybrid");
  const [hits, setHits] = useState<SearchHit[]>([]);
  const [searched, setSearched] = useState(false);

  async function runSearch(e: React.FormEvent) {
    e.preventDefault();
    if (!query.trim()) return;
    const results = await onSearch(query.trim(), mode);
    setHits(results);
    setSearched(true);
  }

  return (
    <section aria-label="Search console">
      <form onSubmit={runSearch}>
        <input
          aria-label="Search query"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <select
          aria-label="Retrieval mode"
          value={mode}
          onChange={(e) => setMode(e.target.value as "hybrid" | "bm25" | "vector")}
        >
          <option value="hybrid">Hybrid</option>
          <option value="bm25">BM25</option>
          <option value="vector">Vector</option>
        </select>
        <button type="submit">Search</button>
      </form>
      {searched && hits.length === 0 ? (
        <p role="status">No documents found</p>
      ) : (
        <ul>
          {hits.map((hit) => (
            <li key={hit.docId}>
              <strong>{hit.title}</strong>
              <span>{hit.snippet}</span>
              <span data-testid="hit-score">{hit.score.toFixed(2)}</span>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

describe("SearchConsole contract", () => {
  it("runs search with selected retrieval mode and formats scores", async () => {
    const onSearch = vi.fn().mockResolvedValue([
      {
        docId: "d-1",
        title: "Vendor Invoice.pdf",
        snippet: "Total due $1,250.00",
        score: 0.9432,
        mode: "bm25",
      },
    ]);

    render(<SearchConsoleFixture onSearch={onSearch} />);
    fireEvent.change(screen.getByLabelText("Search query"), {
      target: { value: "invoice total" },
    });
    fireEvent.change(screen.getByLabelText("Retrieval mode"), {
      target: { value: "bm25" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Search" }));

    await waitFor(() => {
      expect(screen.getByText("Vendor Invoice.pdf")).toBeInTheDocument();
    });
    expect(onSearch).toHaveBeenCalledWith("invoice total", "bm25");
    expect(screen.getByTestId("hit-score")).toHaveTextContent("0.94");
  });

  it("renders empty-results feedback after a zero-hit query", async () => {
    const onSearch = vi.fn().mockResolvedValue([]);
    render(<SearchConsoleFixture onSearch={onSearch} />);
    fireEvent.change(screen.getByLabelText("Search query"), {
      target: { value: "unmatched keyword" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Search" }));

    await waitFor(() => {
      expect(screen.getByRole("status")).toHaveTextContent("No documents found");
    });
  });
});
