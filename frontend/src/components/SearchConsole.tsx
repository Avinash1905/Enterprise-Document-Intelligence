/** Hybrid search console with facet filters and clickable citation cards. */

import React from "react";
import type {
  Citation,
  DocumentKind,
  SearchFilters,
  SearchResponse,
  SecurityClassification,
} from "../types";

export interface SearchConsoleProps {
  query: string;
  alpha: number;
  topK: number;
  filters: SearchFilters;
  response: SearchResponse | null;
  loading: boolean;
  error: string | null;
  onQueryChange: (value: string) => void;
  onAlphaChange: (value: number) => void;
  onTopKChange: (value: number) => void;
  onUpdateFilter: <K extends keyof SearchFilters>(key: K, value: SearchFilters[K]) => void;
  onResetFilters: () => void;
  onSubmit: () => Promise<void>;
  onOpenCitation: (citation: Citation) => void;
}

function toggleArrayValue<T extends string>(current: T[] | undefined, value: T): T[] {
  const existing = current ?? [];
  return existing.includes(value) ? existing.filter((item) => item !== value) : [...existing, value];
}

export const SearchConsole: React.FC<SearchConsoleProps> = ({
  query,
  alpha,
  topK,
  filters,
  response,
  loading,
  error,
  onQueryChange,
  onAlphaChange,
  onTopKChange,
  onUpdateFilter,
  onResetFilters,
  onSubmit,
  onOpenCitation,
}) => {
  const handleFormSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    void onSubmit();
  };

  return (
    <section aria-label="Hybrid search console" className="edi-search-console">
      <form className="edi-search-bar" onSubmit={handleFormSubmit}>
        <input
          type="search"
          aria-label="Search documents"
          placeholder="Search policies, invoices, clauses, or semantic concepts..."
          value={query}
          onChange={(e) => onQueryChange(e.target.value)}
        />
        <label className="edi-slider-label">
          <span>Vector weight α: {alpha.toFixed(2)}</span>
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={alpha}
            onChange={(e) => onAlphaChange(Number(e.target.value))}
          />
        </label>
        <label>
          Top K{" "}
          <select value={topK} onChange={(e) => onTopKChange(Number(e.target.value))}>
            <option value={5}>5</option>
            <option value={10}>10</option>
            <option value={20}>20</option>
            <option value={50}>50</option>
          </select>
        </label>
        <button type="submit" disabled={loading || !query.trim()}>
          {loading ? "Searching..." : "Search"}
        </button>
      </form>

      {error && (
        <p role="alert" className="edi-error-text">
          {error}
        </p>
      )}

      <div className="edi-search-layout">
        <aside className="edi-facets" aria-label="Search facets">
          <div className="edi-facets-header">
            <h3>Filters</h3>
            <button type="button" onClick={onResetFilters}>
              Reset
            </button>
          </div>

          <fieldset>
            <legend>Document Type</legend>
            {(response?.facets.kinds ?? []).length === 0 ? (
              <p className="edi-muted">Run a query to load facets.</p>
            ) : (
              response?.facets.kinds.map((bucket) => {
                const kind = bucket.value as DocumentKind;
                const checked = filters.kinds?.includes(kind) ?? false;
                return (
                  <label key={bucket.value}>
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() =>
                        onUpdateFilter("kinds", toggleArrayValue(filters.kinds, kind))
                      }
                    />
                    {bucket.value.toUpperCase()} ({bucket.count})
                  </label>
                );
              })
            )}
          </fieldset>

          <fieldset>
            <legend>Classification</legend>
            {(response?.facets.classifications ?? []).map((bucket) => {
              const cls = bucket.value as SecurityClassification;
              const checked = filters.classifications?.includes(cls) ?? false;
              return (
                <label key={bucket.value}>
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={() =>
                      onUpdateFilter(
                        "classifications",
                        toggleArrayValue(filters.classifications, cls),
                      )
                    }
                  />
                  {bucket.value} ({bucket.count})
                </label>
              );
            })}
          </fieldset>

          <fieldset>
            <legend>Tags</legend>
            {(response?.facets.tags ?? []).map((bucket) => {
              const checked = filters.tags?.includes(bucket.value) ?? false;
              return (
                <label key={bucket.value}>
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={() =>
                      onUpdateFilter("tags", toggleArrayValue(filters.tags, bucket.value))
                    }
                  />
                  {bucket.value} ({bucket.count})
                </label>
              );
            })}
          </fieldset>
        </aside>

        <div className="edi-results">
          {response && (
            <div className="edi-results-meta">
              <span>
                {response.total} result{response.total === 1 ? "" : "s"} in{" "}
                {response.latencyMs.toFixed(1)} ms
              </span>
            </div>
          )}

          {!response && !loading && (
            <p className="edi-empty">Enter a query above to search indexed enterprise documents.</p>
          )}

          {response?.hits.length === 0 && (
            <p className="edi-empty">No matching chunks found. Try relaxing filters or lowering α.</p>
          )}

          <ul className="edi-citation-list">
            {response?.hits.map((hit) => (
              <li key={hit.chunkId} className="edi-citation-card">
                <header>
                  <div>
                    <strong>{hit.documentTitle}</strong>
                    <span className="edi-muted"> · Page {hit.page}</span>
                  </div>
                  <div className="edi-score-pills">
                    <span className="edi-badge">{hit.kind.toUpperCase()}</span>
                    <span className="edi-badge">Hybrid {hit.hybridScore.toFixed(3)}</span>
                    <span className="edi-muted">
                      BM25 {hit.lexicalScore.toFixed(2)} / Vec {hit.vectorScore.toFixed(2)}
                    </span>
                  </div>
                </header>
                <p>{hit.snippet}</p>
                <footer>
                  <span className="edi-badge">{hit.classification}</span>
                  <button type="button" onClick={() => onOpenCitation(hit.citation)}>
                    Inspect in viewer
                  </button>
                </footer>
              </li>
            ))}
          </ul>
        </div>
      </div>
    </section>
  );
};
