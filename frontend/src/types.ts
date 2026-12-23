/** Shared TypeScript domain contracts for the EDI web console. */

export type DocumentStatus =
  | "queued"
  | "ingesting"
  | "ocr_processing"
  | "parsing"
  | "indexing"
  | "ready"
  | "failed";

export type DocumentKind = "pdf" | "docx" | "xlsx" | "invoice" | "contract" | "image" | "text";

export type PiiCategory =
  | "PERSON"
  | "EMAIL"
  | "PHONE"
  | "SSN"
  | "CREDIT_CARD"
  | "ADDRESS"
  | "ACCOUNT_ID";

export type SecurityClassification = "public" | "internal" | "confidential" | "restricted";

export interface BoundingBox {
  /** Normalized coordinates in [0, 1] relative to rendered page dimensions. */
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface OcrBlock {
  id: string;
  page: number;
  text: string;
  confidence: number;
  blockType: "heading" | "paragraph" | "table" | "key_value" | "footer";
  bbox: BoundingBox;
}

export interface PiiSpan {
  id: string;
  page: number;
  category: PiiCategory;
  rawPreview: string;
  maskedValue: string;
  confidence: number;
  bbox: BoundingBox;
}

export interface DocumentSummary {
  id: string;
  tenantId: string;
  title: string;
  filename: string;
  mimeType: string;
  kind: DocumentKind;
  sizeBytes: number;
  pageCount: number;
  status: DocumentStatus;
  classification: SecurityClassification;
  tags: string[];
  chunkCount: number;
  piiCount: number;
  errorMessage?: string;
  createdAt: string;
  updatedAt: string;
}

export interface DocumentDetail extends DocumentSummary {
  checksumSha256: string;
  ocrQualityScore: number;
  blocks: OcrBlock[];
  piiSpans: PiiSpan[];
  extractedFields: Record<string, string | number | boolean | null>;
}

export interface SearchFilters {
  kinds?: DocumentKind[];
  classifications?: SecurityClassification[];
  tags?: string[];
  dateFrom?: string;
  dateTo?: string;
  minScore?: number;
}

export interface SearchRequest {
  query: string;
  topK?: number;
  alpha?: number;
  filters?: SearchFilters;
}

export interface SearchFacetBucket {
  value: string;
  count: number;
}

export interface Citation {
  chunkId: string;
  documentId: string;
  documentTitle: string;
  page: number;
  snippet: string;
  score: number;
  bbox?: BoundingBox;
}

export interface SearchHit {
  chunkId: string;
  documentId: string;
  documentTitle: string;
  kind: DocumentKind;
  classification: SecurityClassification;
  page: number;
  snippet: string;
  lexicalScore: number;
  vectorScore: number;
  hybridScore: number;
  highlights: string[];
  citation: Citation;
}

export interface SearchResponse {
  query: string;
  total: number;
  latencyMs: number;
  hits: SearchHit[];
  facets: {
    kinds: SearchFacetBucket[];
    classifications: SearchFacetBucket[];
    tags: SearchFacetBucket[];
  };
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  citations: Citation[];
  streaming?: boolean;
  faithfulnessScore?: number;
  error?: string;
  createdAt: string;
}

export interface RagStreamEvent {
  type: "token" | "citation" | "metadata" | "error" | "done";
  token?: string;
  citation?: Citation;
  faithfulnessScore?: number;
  traceId?: string;
  message?: string;
}

export interface AuditEntry {
  id: string;
  timestamp: string;
  actor: string;
  actorRole: "admin" | "analyst" | "viewer" | "service";
  action: "upload" | "view" | "search" | "rag_query" | "export" | "delete" | "pii_unmask";
  resourceId: string;
  resourceType: "document" | "query" | "policy" | "system";
  outcome: "allow" | "deny" | "error";
  ipAddress: string;
  details: string;
}

export interface PaginatedResponse<T> {
  items: T[];
  total: number;
  page: number;
  pageSize: number;
}

export interface ApiErrorPayload {
  code: string;
  message: string;
  traceId?: string;
}

export interface UploadJob {
  localId: string;
  file: File;
  progress: number;
  status: "pending" | "uploading" | "processing" | "ready" | "failed";
  documentId?: string;
  error?: string;
}
