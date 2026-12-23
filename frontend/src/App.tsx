/** Top-level Enterprise Document Intelligence (EDI) application shell. */

import React, { useCallback, useEffect, useState } from "react";
import { defaultApiClient } from "./api";
import { AuditTable } from "./components/AuditTable";
import { DocumentViewer } from "./components/DocumentViewer";
import { RagChat } from "./components/RagChat";
import { SearchConsole } from "./components/SearchConsole";
import { UploadPanel } from "./components/UploadPanel";
import { useDocuments } from "./hooks/useDocuments";
import { useRagChat, useSearch } from "./hooks/useSearch";
import type { AuditEntry, BoundingBox, Citation } from "./types";

type ActiveTab = "documents" | "viewer" | "search" | "chat" | "audit";

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<ActiveTab>("documents");
  const [highlightBbox, setHighlightBbox] = useState<BoundingBox | null>(null);
  const [initialViewerPage, setInitialViewerPage] = useState(1);
  const [auditEntries, setAuditEntries] = useState<AuditEntry[]>([]);
  const [auditLoading, setAuditLoading] = useState(false);

  const docs = useDocuments();
  const search = useSearch();
  const chat = useRagChat();

  const loadAuditLogs = useCallback(async () => {
    setAuditLoading(true);
    try {
      const response = await defaultApiClient.listAuditLogs(1, 100);
      setAuditEntries(response.items);
    } catch {
      setAuditEntries([]);
    } finally {
      setAuditLoading(false);
    }
  }, []);

  useEffect(() => {
    if (activeTab === "audit") {
      void loadAuditLogs();
    }
  }, [activeTab, loadAuditLogs]);

  const handleOpenCitation = useCallback(
    (citation: Citation) => {
      docs.setSelectedId(citation.documentId);
      setInitialViewerPage(citation.page);
      setHighlightBbox(citation.bbox ?? null);
      setActiveTab("viewer");
    },
    [docs],
  );

  const tabs: Array<{ id: ActiveTab; label: string }> = [
    { id: "documents", label: "Ingestion" },
    { id: "viewer", label: "Viewer" },
    { id: "search", label: "Hybrid Search" },
    { id: "chat", label: "RAG Chat" },
    { id: "audit", label: "Audit Log" },
  ];

  return (
    <div className="edi-app">
      <header className="edi-app-header">
        <div>
          <h1>Enterprise Document Intelligence</h1>
          <span className="edi-muted">Ingestion · OCR · Hybrid Search · Grounded RAG</span>
        </div>
        <nav aria-label="Primary navigation" className="edi-nav-tabs">
          {tabs.map((tab) => (
            <button
              key={tab.id}
              type="button"
              className={activeTab === tab.id ? "active" : ""}
              aria-current={activeTab === tab.id ? "page" : undefined}
              onClick={() => setActiveTab(tab.id)}
            >
              {tab.label}
            </button>
          ))}
        </nav>
      </header>

      <main className="edi-app-main">
        {activeTab === "documents" && (
          <UploadPanel
            documents={docs.documents}
            uploads={docs.uploads}
            loading={docs.loading}
            statusFilter={docs.statusFilter}
            selectedId={docs.selectedId}
            onFilterChange={docs.setStatusFilter}
            onSelectDocument={(id) => {
              docs.setSelectedId(id);
              setHighlightBbox(null);
              setActiveTab("viewer");
            }}
            onDeleteDocument={docs.removeDocument}
            onUploadFiles={docs.enqueueUploads}
            onClearUploads={docs.clearCompletedUploads}
            onRefresh={docs.refresh}
          />
        )}

        {activeTab === "viewer" && (
          <DocumentViewer
            document={docs.selectedDetail}
            loading={docs.detailLoading}
            initialPage={initialViewerPage}
            highlightBbox={highlightBbox}
          />
        )}

        {activeTab === "search" && (
          <SearchConsole
            query={search.query}
            alpha={search.alpha}
            topK={search.topK}
            filters={search.filters}
            response={search.response}
            loading={search.loading}
            error={search.error}
            onQueryChange={search.setQuery}
            onAlphaChange={search.setAlpha}
            onTopKChange={search.setTopK}
            onUpdateFilter={search.updateFilter}
            onResetFilters={search.resetFilters}
            onSubmit={search.execute}
            onOpenCitation={handleOpenCitation}
          />
        )}

        {activeTab === "chat" && (
          <RagChat
            messages={chat.messages}
            streaming={chat.streaming}
            error={chat.error}
            scopedDocumentIds={docs.selectedId ? [docs.selectedId] : []}
            onSend={chat.sendMessage}
            onStop={chat.stop}
            onClear={chat.clear}
            onOpenCitation={handleOpenCitation}
          />
        )}

        {activeTab === "audit" && (
          <AuditTable entries={auditEntries} loading={auditLoading} onRefresh={loadAuditLogs} />
        )}
      </main>
    </div>
  );
};

export default App;
