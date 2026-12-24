import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import React, { useMemo, useState } from "react";

interface AuditEntry {
  id: string;
  actor: string;
  action: "UPLOAD" | "DELETE" | "SEARCH" | "EXPORT";
  documentId: string;
  timestamp: string;
  status: "SUCCESS" | "DENIED";
}

function AuditTableFixture({
  entries,
  onSelect,
}: {
  entries: AuditEntry[];
  onSelect?: (entry: AuditEntry) => void;
}) {
  const [filter, setFilter] = useState("");
  const [sortAsc, setSortAsc] = useState(false);

  const visible = useMemo(() => {
    const q = filter.trim().toLowerCase();
    const filtered = q
      ? entries.filter(
          (e) =>
            e.actor.toLowerCase().includes(q) ||
            e.action.toLowerCase().includes(q) ||
            e.documentId.toLowerCase().includes(q),
        )
      : entries;
    return [...filtered].sort((a, b) =>
      sortAsc
        ? a.timestamp.localeCompare(b.timestamp)
        : b.timestamp.localeCompare(a.timestamp),
    );
  }, [entries, filter, sortAsc]);

  return (
    <section aria-label="Audit log">
      <input
        aria-label="Filter audit events"
        placeholder="Filter events..."
        value={filter}
        onChange={(e) => setFilter(e.target.value)}
      />
      <button type="button" onClick={() => setSortAsc((prev) => !prev)}>
        Sort: {sortAsc ? "Oldest" : "Newest"}
      </button>
      {visible.length === 0 ? (
        <p role="status">No matching audit events</p>
      ) : (
        <table>
          <thead>
            <tr>
              <th>Actor</th>
              <th>Action</th>
              <th>Document</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
            {visible.map((entry) => (
              <tr key={entry.id} onClick={() => onSelect?.(entry)}>
                <td>{entry.actor}</td>
                <td>{entry.action}</td>
                <td>{entry.documentId}</td>
                <td>{entry.status}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}

const SAMPLE_ENTRIES: AuditEntry[] = [
  {
    id: "evt-1",
    actor: "alice@acme.example",
    action: "UPLOAD",
    documentId: "doc-101",
    timestamp: "2026-04-01T09:00:00Z",
    status: "SUCCESS",
  },
  {
    id: "evt-2",
    actor: "bob@acme.example",
    action: "DELETE",
    documentId: "doc-202",
    timestamp: "2026-04-02T12:30:00Z",
    status: "DENIED",
  },
];

describe("AuditTable contract", () => {
  it("renders entries sorted newest-first and toggles sort order", () => {
    render(<AuditTableFixture entries={SAMPLE_ENTRIES} />);
    const rows = screen.getAllByRole("row");
    expect(rows[1]).toHaveTextContent("bob@acme.example");
    expect(rows[2]).toHaveTextContent("alice@acme.example");

    fireEvent.click(screen.getByRole("button", { name: /Sort:/i }));
    const resorted = screen.getAllByRole("row");
    expect(resorted[1]).toHaveTextContent("alice@acme.example");
  });

  it("filters events by actor, action, or document id", () => {
    render(<AuditTableFixture entries={SAMPLE_ENTRIES} />);
    fireEvent.change(screen.getByLabelText("Filter audit events"), {
      target: { value: "doc-101" },
    });
    expect(screen.getByText("alice@acme.example")).toBeInTheDocument();
    expect(screen.queryByText("bob@acme.example")).not.toBeInTheDocument();
  });

  it("shows empty status message when no entries match", () => {
    render(<AuditTableFixture entries={SAMPLE_ENTRIES} />);
    fireEvent.change(screen.getByLabelText("Filter audit events"), {
      target: { value: "nonexistent" },
    });
    expect(screen.getByRole("status")).toHaveTextContent("No matching audit events");
  });

  it("invokes onSelect callback when a row is clicked", () => {
    const onSelect = vi.fn();
    render(<AuditTableFixture entries={SAMPLE_ENTRIES} onSelect={onSelect} />);
    fireEvent.click(screen.getByText("doc-202"));
    expect(onSelect).toHaveBeenCalledTimes(1);
    expect(onSelect).toHaveBeenCalledWith(SAMPLE_ENTRIES[1]);
  });
});
