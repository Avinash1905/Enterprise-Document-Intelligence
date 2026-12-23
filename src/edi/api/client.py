"""Python SDK client for the Enterprise Document Intelligence HTTP API."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Iterator, Mapping

try:  # Optional httpx dependency
    import httpx  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]


class EDIAPIError(RuntimeError):
    """Raised when the EDI API returns a non-2xx response or transport error."""

    def __init__(self, status_code: int, message: str, *, payload: Any = None) -> None:
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code
        self.payload = payload


@dataclass(frozen=True)
class SSEEvent:
    """Parsed Server-Sent Event frame returned by ``stream_query``."""

    event: str
    data: dict[str, Any]


def iter_sse_events(lines: Iterator[str]) -> Iterator[SSEEvent]:
    """Parse SSE event/data lines into structured ``SSEEvent`` objects."""
    event_name = "message"
    data_lines: list[str] = []
    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            if data_lines:
                raw_json = "\n".join(data_lines)
                try:
                    parsed = json.loads(raw_json)
                except json.JSONDecodeError:
                    parsed = {"raw": raw_json}
                yield SSEEvent(event=event_name, data=parsed if isinstance(parsed, dict) else {"value": parsed})
                event_name = "message"
                data_lines.clear()
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip())


class EDIClient:
    """Lightweight, typed SDK client supporting JWT or API-key authentication."""

    def __init__(
        self,
        base_url: str,
        *,
        bearer_token: str | None = None,
        api_key: str | None = None,
        timeout: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.bearer_token = bearer_token
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max(0, max_retries)

    def _headers(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.bearer_token:
            headers["Authorization"] = f"Bearer {self.bearer_token}"
        elif self.api_key:
            headers["X-API-Key"] = self.api_key
        if extra:
            headers.update(extra)
        return headers

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, object] | None = None,
        body: Mapping[str, object] | None = None,
    ) -> Any:
        url = f"{self.base_url}{path}"
        if params:
            query = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
            if query:
                url = f"{url}?{query}"

        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = self._headers()

        for attempt in range(self.max_retries + 1):
            try:
                if httpx is not None:
                    resp = httpx.request(method, url, headers=headers, json=body, timeout=self.timeout)
                    if resp.status_code >= 400:
                        if resp.status_code in {429, 502, 503, 504} and attempt < self.max_retries:
                            time.sleep(0.2 * (2 ** attempt))
                            continue
                        raise EDIAPIError(resp.status_code, resp.text)
                    return resp.json() if resp.content else None

                req = urllib.request.Request(url, data=data, headers=headers, method=method)
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8")
                    return json.loads(raw) if raw else None
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                if exc.code in {429, 502, 503, 504} and attempt < self.max_retries:
                    time.sleep(0.2 * (2 ** attempt))
                    continue
                raise EDIAPIError(exc.code, detail) from exc
            except urllib.error.URLError as exc:
                if attempt < self.max_retries:
                    time.sleep(0.2 * (2 ** attempt))
                    continue
                raise EDIAPIError(0, str(exc)) from exc
        raise EDIAPIError(0, "Request failed after retries")

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def create_document(
        self,
        title: str,
        content: str,
        *,
        document_class: str = "general",
        classification_level: int = 1,
        tags: list[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/v1/documents",
            body={
                "title": title,
                "content": content,
                "document_class": document_class,
                "classification_level": classification_level,
                "tags": tags or [],
                "metadata": dict(metadata or {}),
            },
        )

    def list_documents(self, *, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        return self._request("GET", "/v1/documents", params={"limit": limit, "offset": offset})

    def search(self, query: str, *, top_k: int = 8) -> dict[str, Any]:
        return self._request("POST", "/v1/search", body={"query": query, "top_k": top_k})

    def query(
        self,
        query: str,
        *,
        top_k: int = 8,
        enable_multi_hop: bool = True,
        max_context_tokens: int = 3000,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/v1/query",
            body={
                "query": query,
                "top_k": top_k,
                "enable_multi_hop": enable_multi_hop,
                "max_context_tokens": max_context_tokens,
            },
        )

    def stream_query(self, query: str, *, top_k: int = 8) -> Iterator[SSEEvent]:
        url = f"{self.base_url}/v1/query/stream"
        headers = self._headers({"Accept": "text/event-stream"})
        body = json.dumps({"query": query, "top_k": top_k}).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                lines = (raw.decode("utf-8", errors="replace") for raw in resp)
                yield from iter_sse_events(lines)
        except urllib.error.HTTPError as exc:
            raise EDIAPIError(exc.code, exc.read().decode("utf-8", errors="replace")) from exc

    def verify_audit(self) -> dict[str, Any]:
        return self._request("GET", "/v1/admin/audit/verify")
