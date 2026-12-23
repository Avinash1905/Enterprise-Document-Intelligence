/** Security and compliance audit log table with filtering and CSV export. */

import React, { useMemo, useState } from "react";
import type { AuditEntry } from "../types";

export interface AuditTableProps {
  entries: AuditEntry[];
  loading?: boolean;
  onRefresh?: () => Promise<void>;
}

function escapeCsvCell(value: string): string {
  if (/[",\n\r]/.test(value)) {
    return `"${value.replace(/"/g, '""')}"`;
  }
  return value;
}

export function serializeAuditCsv(entries: AuditEntry[]): string {
  const header = [
    "timestamp",
    "actor",
    "actorRole",
    "action",
    "resourceType",
    "resourceId",
    "outcome",
    "ipAddress",
    "details",
  ];
  const rows = entries.map((entry) =>
    [
      entry.timestamp,
      entry.actor,
      entry.actorRole,
      entry.action,
      entry.resourceType,
      entry.resourceId,
      entry.outcome,
      entry.ipAddress,
      entry.details,
    ]
      .map(escapeCsvCell)
      .join(","),
  );
  return [header.join(","), ...rows].join("\n");
}

export const AuditTable: React.FC<AuditTableProps> = ({
  entries,
  loading = false,
  onRefresh,
}) => {
  const [actionFilter, setActionFilter] = useState<string>("all");
  const [outcomeFilter, setOutcomeFilter] = useState<string>("all");
  const [searchTerm, setSearchTerm] = useState("");

  const filtered = useMemo(() => {
    const q = searchTerm.trim().toLowerCase();
    return entries.filter((entry) => {
      if (actionFilter !== "all" && entry.action !== actionFilter) return false;
      if (outcomeFilter !== "all" && entry.outcome !== outcomeFilter) return false;
      if (!q) return true;
      return (
        entry.actor.toLowerCase().includes(q) ||
        entry.resourceId.toLowerCase().includes(q) ||
        entry.details.toLowerCase().includes(q)
      );
    });
  }, [actionFilter, entries, outcomeFilter, searchTerm]);

  const handleExportCsv = () => {
    const csv = serializeAuditCsv(filtered);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `edi-audit-${new Date().toISOString().slice(0, 10)}.csv`;
    anchor.click();
    URL.revokeObjectURL(url);
  };

  return (
    <section aria-label="Security audit log" className="edi-panel">
      <header className="edi-panel-header">
        <div>
          <h2>Audit Log</h2>
          <p className="edi-muted">Immutable access, search, RAG, and PII unmask events.</p>
        </div>
        <div className="edi-toolbar-controls">
          <button type="button" onClick={handleExportCsv} disabled={filtered.length === 0}>
            Export CSV
          </button>
          {onRefresh && (
            <button type="button" onClick={() => void onRefresh()} disabled={loading}>
              {loading ? "Refreshing..." : "Refresh"}
            </button>
          )}
        </div>
      </header>

      <div className="edi-upload-controls">
        <input
          type="search"
          aria-label="Filter audit events"
          placeholder="Filter by actor, resource ID, or details..."
          value={searchTerm}
          onChange={(e) => setSearchTerm(e.target.value)}
        />
        <select value={actionFilter} onChange={(e) => setActionFilter(e.target.value)}>
          <option value="all">All actions</option>
          <option value="upload">upload</option>
          <option value="view">view</option>
          <option value="search">search</option>
          <option value="rag_query">rag_query</option>
          <option value="export">export</option>
          <option value="delete">delete</option>
          <option value="pii_unmask">pii_unmask</option>
        </select>
        <select value={outcomeFilter} onChange={(e) => setOutcomeFilter(e.target.value)}>
          <option value="all">All outcomes</option>
          <option value="allow">allow</option>
          <option value="deny">deny</option>
          <option value="error">error</option>
        </select>
      </div>

      <table className="edi-table">
        <thead>
          <tr>
            <th>Timestamp</th>
            <th>Actor</th>
            <th>Action</th>
            <th>Resource</th>
            <th>Outcome</th>
            <th>IP</th>
            <th>Details</th>
          </tr>
        </thead>
        <tbody>
          {filtered.length === 0 ? (
            <tr>
              <td colSpan={7} className="edi-empty">
                No audit entries match the current filters.
              </td>
            </tr>
          ) : (
            filtered.map((entry) => (
              <tr key={entry.id}>
                <td>{new Date(entry.timestamp).toLocaleString()}</td>
                <td>
                  {entry.actor} <span className="edi-muted">({entry.actorRole})</span>
                </td>
                <td>{entry.action}</td>
                <td>
                  {entry.resourceType}:{entry.resourceId}
                </td>
                <td>
                  <span className={`edi-badge outcome-${entry.outcome}`}>{entry.outcome}</span>
                </td>
                <td>{entry.ipAddress}</td>
                <td>{entry.details}</td>
              </tr>
            ))
          )}
        </tbody>
      </table>
    </section>
  );
};
