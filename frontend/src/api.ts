/** Typed REST API client and SSE streaming parser for EDI backend services. */

import type {
  ApiErrorPayload,
  AuditEntry,
  DocumentDetail,
  DocumentSummary,
  PaginatedResponse,
  RagStreamEvent,
  SearchRequest,
  SearchResponse,
} from "./types";

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly traceId?: string;

  constructor(status: number, payload: ApiErrorPayload) {
    super(payload.message || `Request failed with status ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.code = payload.code || "HTTP_ERROR";
    this.traceId = payload.traceId;
  }
}

export interface ApiClientConfig {
  baseUrl: string;
  getAccessToken?: () => string | null;
  tenantId?: string;
  defaultTimeoutMs?: number;
}

function normalizeBaseUrl(url: string): string {
  return url.replace(/\/+$/, "");
}

function buildQuery(params: Record<string, string | number | boolean | undefined>): string {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== "") {
      search.set(key, String(value));
    }
  }
  const encoded = search.toString();
  return encoded ? `?${encoded}` : "";
}

/**
 * Parse a `text/event-stream` response body into typed JSON SSE events.
 * Handles multi-line `data:` frames split across arbitrary network chunks.
 */
export async function streamSseEvents<T>(
  response: Response,
  onEvent: (event: T) => void,
  signal?: AbortSignal,
): Promise<void> {
  if (!response.body) {
    throw new ApiError(response.status, {
      code: "EMPTY_STREAM",
      message: "SSE response did not include a readable body.",
    });
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  try {
    while (true) {
      if (signal?.aborted) {
        await reader.cancel();
        return;
      }
      const { value, done } = await reader.read();
      if (done) {
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      const frames = buffer.split("\n\n");
      buffer = frames.pop() ?? "";

      for (const frame of frames) {
        const dataLines = frame
          .split("\n")
          .filter((line) => line.startsWith("data:"))
          .map((line) => line.slice(5).trimStart());
        if (dataLines.length === 0) {
          continue;
        }
        const rawPayload = dataLines.join("\n").trim();
        if (rawPayload === "[DONE]") {
          return;
        }
        try {
          onEvent(JSON.parse(rawPayload) as T);
        } catch (err) {
          throw new ApiError(502, {
            code: "INVALID_SSE_JSON",
            message: err instanceof Error ? err.message : "Failed to parse SSE event payload.",
          });
        }
      }
    }
  } finally {
    reader.releaseLock();
  }
}

export class EdiApiClient {
  private readonly baseUrl: string;
  private readonly getAccessToken?: () => string | null;
  private readonly tenantId?: string;
  private readonly defaultTimeoutMs: number;

  constructor(config: ApiClientConfig) {
    this.baseUrl = normalizeBaseUrl(config.baseUrl);
    this.getAccessToken = config.getAccessToken;
    this.tenantId = config.tenantId;
    this.defaultTimeoutMs = config.defaultTimeoutMs ?? 30_000;
  }

  private buildHeaders(extra?: HeadersInit, isJson = true): Headers {
    const headers = new Headers(extra);
    if (isJson && !headers.has("Content-Type")) {
      headers.set("Content-Type", "application/json");
    }
    const token = this.getAccessToken?.();
    if (token) {
      headers.set("Authorization", `Bearer ${token}`);
    }
    if (this.tenantId) {
      headers.set("X-Tenant-Id", this.tenantId);
    }
    return headers;
  }

  private async request<T>(
    path: string,
    init: RequestInit = {},
    timeoutMs = this.defaultTimeoutMs,
  ): Promise<T> {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    const parentSignal = init.signal;
    const onParentAbort = () => controller.abort();
    parentSignal?.addEventListener("abort", onParentAbort, { once: true });

    try {
      const response = await fetch(`${this.baseUrl}${path}`, {
        ...init,
        signal: controller.signal,
        headers: this.buildHeaders(init.headers, !(init.body instanceof FormData)),
      });

      if (!response.ok) {
        let payload: ApiErrorPayload = {
          code: "HTTP_ERROR",
          message: response.statusText || "Request failed",
        };
        try {
          payload = (await response.json()) as ApiErrorPayload;
        } catch {
          // Keep default fallback payload when server returns non-JSON body.
        }
        throw new ApiError(response.status, payload);
      }

      if (response.status === 204) {
        return undefined as T;
      }
      return (await response.json()) as T;
    } finally {
      clearTimeout(timer);
      parentSignal?.removeEventListener("abort", onParentAbort);
    }
  }

  listDocuments(
    page = 1,
    pageSize = 25,
    status?: string,
    signal?: AbortSignal,
  ): Promise<PaginatedResponse<DocumentSummary>> {
    const qs = buildQuery({ page, page_size: pageSize, status });
    return this.request<PaginatedResponse<DocumentSummary>>(`/v1/documents${qs}`, { signal });
  }

  getDocument(documentId: string, signal?: AbortSignal): Promise<DocumentDetail> {
    return this.request<DocumentDetail>(`/v1/documents/${encodeURIComponent(documentId)}`, {
      signal,
    });
  }

  uploadDocument(
    file: File,
    tags: string[] = [],
    classification = "internal",
  ): Promise<DocumentSummary> {
    const form = new FormData();
    form.append("file", file);
    form.append("classification", classification);
    if (tags.length > 0) {
      form.append("tags", JSON.stringify(tags));
    }
    return this.request<DocumentSummary>(
      "/v1/documents/upload",
      { method: "POST", body: form },
      120_000,
    );
  }

  deleteDocument(documentId: string): Promise<void> {
    return this.request<void>(`/v1/documents/${encodeURIComponent(documentId)}`, {
      method: "DELETE",
    });
  }

  search(payload: SearchRequest, signal?: AbortSignal): Promise<SearchResponse> {
    return this.request<SearchResponse>("/v1/search", {
      method: "POST",
      body: JSON.stringify(payload),
      signal,
    });
  }

  listAuditLogs(
    page = 1,
    pageSize = 50,
    action?: string,
    signal?: AbortSignal,
  ): Promise<PaginatedResponse<AuditEntry>> {
    const qs = buildQuery({ page, page_size: pageSize, action });
    return this.request<PaginatedResponse<AuditEntry>>(`/v1/audit${qs}`, { signal });
  }

  async streamRagAnswer(
    question: string,
    documentIds: string[],
    onEvent: (event: RagStreamEvent) => void,
    signal?: AbortSignal,
  ): Promise<void> {
    const response = await fetch(`${this.baseUrl}/v1/rag/stream`, {
      method: "POST",
      headers: this.buildHeaders({ Accept: "text/event-stream" }, true),
      body: JSON.stringify({ question, document_ids: documentIds }),
      signal,
    });
    if (!response.ok) {
      throw new ApiError(response.status, {
        code: "RAG_STREAM_FAILED",
        message: `RAG stream failed with status ${response.status}`,
      });
    }
    await streamSseEvents<RagStreamEvent>(response, onEvent, signal);
  }
}

export const defaultApiClient = new EdiApiClient({
  baseUrl: "/api",
});
