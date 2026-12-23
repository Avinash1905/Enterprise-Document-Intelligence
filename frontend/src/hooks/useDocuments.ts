/** React hooks for managing document inventory, detail loading, and uploads. */

import { useCallback, useEffect, useRef, useState } from "react";
import { defaultApiClient, type EdiApiClient } from "../api";
import type {
  DocumentDetail,
  DocumentStatus,
  DocumentSummary,
  SecurityClassification,
  UploadJob,
} from "../types";

const ACTIVE_STATUSES: ReadonlySet<DocumentStatus> = new Set([
  "queued",
  "ingesting",
  "ocr_processing",
  "parsing",
  "indexing",
]);

export interface UseDocumentsOptions {
  client?: EdiApiClient;
  pageSize?: number;
  pollIntervalMs?: number;
}

export function useDocuments(options: UseDocumentsOptions = {}) {
  const client = options.client ?? defaultApiClient;
  const pageSize = options.pageSize ?? 25;
  const pollIntervalMs = options.pollIntervalMs ?? 4_000;

  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const [statusFilter, setStatusFilter] = useState<DocumentStatus | undefined>(undefined);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [selectedDetail, setSelectedDetail] = useState<DocumentDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [detailLoading, setDetailLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [uploads, setUploads] = useState<UploadJob[]>([]);

  const abortRef = useRef<AbortController | null>(null);

  const refresh = useCallback(async () => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setLoading(true);
    setError(null);
    try {
      const response = await client.listDocuments(page, pageSize, statusFilter, controller.signal);
      setDocuments(response.items);
      setTotal(response.total);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      setError(err instanceof Error ? err.message : "Failed to load documents");
    } finally {
      setLoading(false);
    }
  }, [client, page, pageSize, statusFilter]);

  useEffect(() => {
    void refresh();
    return () => abortRef.current?.abort();
  }, [refresh]);

  useEffect(() => {
    const hasInFlight = documents.some((doc) => ACTIVE_STATUSES.has(doc.status));
    if (!hasInFlight) {
      return;
    }
    const timer = window.setInterval(() => {
      void refresh();
    }, pollIntervalMs);
    return () => window.clearInterval(timer);
  }, [documents, pollIntervalMs, refresh]);

  useEffect(() => {
    if (!selectedId) {
      setSelectedDetail(null);
      return;
    }
    const controller = new AbortController();
    setDetailLoading(true);
    client
      .getDocument(selectedId, controller.signal)
      .then((detail) => {
        setSelectedDetail(detail);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") {
          return;
        }
        setError(err instanceof Error ? err.message : "Failed to load document detail");
      })
      .finally(() => setDetailLoading(false));

    return () => controller.abort();
  }, [client, selectedId]);

  const enqueueUploads = useCallback(
    async (
      files: File[],
      tags: string[] = [],
      classification: SecurityClassification = "internal",
    ) => {
      const newJobs: UploadJob[] = files.map((file, idx) => ({
        localId: `${Date.now()}-${idx}-${file.name}`,
        file,
        progress: 0,
        status: "pending",
      }));
      setUploads((prev) => [...newJobs, ...prev]);

      for (const job of newJobs) {
        setUploads((prev) =>
          prev.map((j) => (j.localId === job.localId ? { ...j, status: "uploading", progress: 25 } : j)),
        );
        try {
          const created = await client.uploadDocument(job.file, tags, classification);
          setUploads((prev) =>
            prev.map((j) =>
              j.localId === job.localId
                ? { ...j, status: "processing", progress: 85, documentId: created.id }
                : j,
            ),
          );
          void refresh();
        } catch (err) {
          const message = err instanceof Error ? err.message : "Upload failed";
          setUploads((prev) =>
            prev.map((j) =>
              j.localId === job.localId ? { ...j, status: "failed", progress: 0, error: message } : j,
            ),
          );
        }
      }
    },
    [client, refresh],
  );

  const removeDocument = useCallback(
    async (documentId: string) => {
      await client.deleteDocument(documentId);
      if (selectedId === documentId) {
        setSelectedId(null);
      }
      await refresh();
    },
    [client, refresh, selectedId],
  );

  const clearCompletedUploads = useCallback(() => {
    setUploads((prev) => prev.filter((job) => job.status !== "ready" && job.status !== "failed"));
  }, []);

  return {
    documents,
    total,
    page,
    pageSize,
    statusFilter,
    selectedId,
    selectedDetail,
    loading,
    detailLoading,
    error,
    uploads,
    setPage,
    setStatusFilter,
    setSelectedId,
    refresh,
    enqueueUploads,
    removeDocument,
    clearCompletedUploads,
  };
}
