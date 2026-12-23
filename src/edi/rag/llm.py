"""LLM provider abstraction, retry/rate-limit controls, failover router, and SSE streaming."""

from __future__ import annotations

import json
import random
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterator, Mapping, Protocol, Sequence, runtime_checkable

try:  # Optional dependency for pooled keep-alive HTTP connections
    import httpx  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass(frozen=True)
class Message:
    """Single chat message passed to an LLM provider."""

    role: Role
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role.value, "content": self.content}


@dataclass(frozen=True)
class LLMConfig:
    """Generation configuration for an LLM invocation."""

    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_tokens: int = 1024
    top_p: float = 1.0
    timeout_seconds: float = 30.0
    stop: tuple[str, ...] = ()
    extra: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class UsageStats:
    """Token usage accounting for a single completion."""

    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True)
class LLMResponse:
    """Non-streaming completion response."""

    content: str
    model: str
    provider: str
    usage: UsageStats = field(default_factory=UsageStats)
    finish_reason: str = "stop"
    latency_ms: float = 0.0


@dataclass(frozen=True)
class StreamChunk:
    """Single incremental token/text delta from a streaming completion."""

    delta: str
    index: int
    provider: str
    model: str
    is_final: bool = False
    finish_reason: str | None = None


class LLMError(RuntimeError):
    """Base error raised by LLM providers."""

    def __init__(self, message: str, *, retryable: bool = False, status_code: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


@runtime_checkable
class LLMProvider(Protocol):
    """Protocol implemented by all LLM backends."""

    name: str

    def generate(self, messages: Sequence[Message], config: LLMConfig | None = None) -> LLMResponse: ...

    def stream(self, messages: Sequence[Message], config: LLMConfig | None = None) -> Iterator[StreamChunk]: ...


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff retry policy with bounded jitter."""

    max_attempts: int = 3
    base_delay_seconds: float = 0.25
    max_delay_seconds: float = 8.0
    jitter: float = 0.2

    def delay_for(self, attempt: int) -> float:
        exp = min(self.max_delay_seconds, self.base_delay_seconds * (2 ** max(0, attempt - 1)))
        span = exp * self.jitter
        return max(0.0, exp + random.uniform(-span, span))


class TokenBucketRateLimiter:
    """Thread-safe token bucket limiting requests per second."""

    def __init__(self, rate_per_second: float, capacity: int | None = None) -> None:
        if rate_per_second <= 0:
            raise ValueError("rate_per_second must be positive")
        self.rate = rate_per_second
        self.capacity = float(capacity if capacity is not None else max(1, int(rate_per_second)))
        self._tokens = self.capacity
        self._last = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, tokens: float = 1.0, *, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = now - self._last
                self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
                self._last = now
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return True
                wait_for = (tokens - self._tokens) / self.rate
            if time.monotonic() + wait_for > deadline:
                return False
            time.sleep(min(wait_for, 0.1))


class MockLLMProvider:
    """Deterministic local provider that extracts cited sentences from context for testing/dev."""

    def __init__(self, name: str = "mock", *, chunk_words: int = 4) -> None:
        self.name = name
        self.chunk_words = max(1, chunk_words)
        self.calls: list[list[Message]] = []

    def _synthesize(self, messages: Sequence[Message]) -> str:
        user_text = next((m.content for m in reversed(messages) if m.role == Role.USER), "")
        source_blocks = re.findall(r"\[(S\d+)\][^\n]*\n([^\[]+)", user_text)
        if not source_blocks:
            return "Based on the available information, no cited context excerpts were supplied."
        parts: list[str] = []
        for label, body in source_blocks[:3]:
            first_sentence = re.split(r"(?<=[.!?])\s+", body.strip())[0]
            if first_sentence:
                snippet = first_sentence.rstrip(".")
                parts.append(f"{snippet} [{label}].")
        return " ".join(parts) if parts else "Insufficient context to answer the question."

    def generate(self, messages: Sequence[Message], config: LLMConfig | None = None) -> LLMResponse:
        cfg = config or LLMConfig()
        start = time.perf_counter()
        self.calls.append(list(messages))
        text = self._synthesize(messages)
        prompt_toks = sum(max(1, len(m.content) // 4) for m in messages)
        comp_toks = max(1, len(text) // 4)
        return LLMResponse(
            content=text,
            model=cfg.model,
            provider=self.name,
            usage=UsageStats(prompt_tokens=prompt_toks, completion_tokens=comp_toks),
            latency_ms=(time.perf_counter() - start) * 1000.0,
        )

    def stream(self, messages: Sequence[Message], config: LLMConfig | None = None) -> Iterator[StreamChunk]:
        cfg = config or LLMConfig()
        self.calls.append(list(messages))
        words = self._synthesize(messages).split()
        idx = 0
        for start in range(0, len(words), self.chunk_words):
            piece = " ".join(words[start : start + self.chunk_words])
            if start > 0:
                piece = " " + piece
            yield StreamChunk(delta=piece, index=idx, provider=self.name, model=cfg.model)
            idx += 1
        yield StreamChunk(
            delta="",
            index=idx,
            provider=self.name,
            model=cfg.model,
            is_final=True,
            finish_reason="stop",
        )


def parse_sse_lines(lines: Iterator[str]) -> Iterator[dict[str, object]]:
    """Parse Server-Sent Events lines into JSON payload dicts until ``[DONE]``."""
    data_buf: list[str] = []
    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            if not data_buf:
                continue
            payload = "\n".join(data_buf).strip()
            data_buf.clear()
            if payload == "[DONE]":
                return
            try:
                decoded = json.loads(payload)
                if isinstance(decoded, dict):
                    yield decoded
            except json.JSONDecodeError:
                continue
        elif line.startswith("data:"):
            data_buf.append(line[5:].lstrip())


class OpenAICompatibleProvider:
    """HTTP client targeting any OpenAI-compatible ``/v1/chat/completions`` endpoint."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        name: str = "openai-compat",
        retry_policy: RetryPolicy | None = None,
        rate_limiter: TokenBucketRateLimiter | None = None,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.retry_policy = retry_policy or RetryPolicy()
        self.rate_limiter = rate_limiter

    def _build_payload(self, messages: Sequence[Message], cfg: LLMConfig, *, stream: bool) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": cfg.model,
            "messages": [m.to_dict() for m in messages],
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
            "top_p": cfg.top_p,
            "stream": stream,
        }
        if cfg.stop:
            payload["stop"] = list(cfg.stop)
        payload.update(cfg.extra)
        return payload

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def _acquire_slot(self) -> None:
        if self.rate_limiter is not None and not self.rate_limiter.acquire():
            raise LLMError("Local LLM rate limit timeout", retryable=True, status_code=429)

    def _post_json(self, payload: dict[str, object], timeout: float) -> dict[str, object]:
        url = f"{self.base_url}/v1/chat/completions"
        if httpx is not None:
            resp = httpx.post(url, json=payload, headers=self._headers(), timeout=timeout)
            if resp.status_code >= 400:
                retryable = resp.status_code in {408, 429} or resp.status_code >= 500
                raise LLMError(resp.text, retryable=retryable, status_code=resp.status_code)
            return resp.json()

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            retryable = exc.code in {408, 429} or exc.code >= 500
            detail = exc.read().decode("utf-8", errors="replace")
            raise LLMError(detail, retryable=retryable, status_code=exc.code) from exc
        except urllib.error.URLError as exc:
            raise LLMError(str(exc), retryable=True) from exc

    def generate(self, messages: Sequence[Message], config: LLMConfig | None = None) -> LLMResponse:
        cfg = config or LLMConfig()
        payload = self._build_payload(messages, cfg, stream=False)
        last_err: LLMError | None = None

        for attempt in range(1, self.retry_policy.max_attempts + 1):
            self._acquire_slot()
            start = time.perf_counter()
            try:
                data = self._post_json(payload, cfg.timeout_seconds)
                choices = data.get("choices") or []
                if not isinstance(choices, list) or not choices:
                    raise LLMError("Malformed completion response: missing choices")
                first = choices[0]
                content = first.get("message", {}).get("content", "")
                usage_raw = data.get("usage") or {}
                usage = UsageStats(
                    prompt_tokens=int(usage_raw.get("prompt_tokens", 0)),
                    completion_tokens=int(usage_raw.get("completion_tokens", 0)),
                )
                return LLMResponse(
                    content=str(content),
                    model=str(data.get("model", cfg.model)),
                    provider=self.name,
                    usage=usage,
                    finish_reason=str(first.get("finish_reason", "stop")),
                    latency_ms=(time.perf_counter() - start) * 1000.0,
                )
            except LLMError as exc:
                last_err = exc
                if not exc.retryable or attempt >= self.retry_policy.max_attempts:
                    raise
                time.sleep(self.retry_policy.delay_for(attempt))

        assert last_err is not None
        raise last_err

    def stream(self, messages: Sequence[Message], config: LLMConfig | None = None) -> Iterator[StreamChunk]:
        cfg = config or LLMConfig()
        self._acquire_slot()
        url = f"{self.base_url}/v1/chat/completions"
        payload = self._build_payload(messages, cfg, stream=True)
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=cfg.timeout_seconds) as resp:
                lines = (raw.decode("utf-8", errors="replace") for raw in resp)
                idx = 0
                for event in parse_sse_lines(lines):
                    choices = event.get("choices")
                    if not isinstance(choices, list) or not choices:
                        continue
                    choice = choices[0]
                    delta = choice.get("delta", {}).get("content", "")
                    finish = choice.get("finish_reason")
                    if delta or finish:
                        yield StreamChunk(
                            delta=str(delta),
                            index=idx,
                            provider=self.name,
                            model=str(event.get("model", cfg.model)),
                            is_final=finish is not None,
                            finish_reason=str(finish) if finish is not None else None,
                        )
                        idx += 1
        except urllib.error.URLError as exc:
            raise LLMError(str(exc), retryable=True) from exc


@dataclass
class _CircuitState:
    failures: int = 0
    opened_until: float = 0.0


class ProviderRouter:
    """Routes requests across ordered fallback providers with per-provider circuit breakers."""

    def __init__(
        self,
        providers: Sequence[LLMProvider],
        *,
        failure_threshold: int = 3,
        cooldown_seconds: float = 30.0,
    ) -> None:
        if not providers:
            raise ValueError("ProviderRouter requires at least one provider")
        self.providers = list(providers)
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._states: dict[str, _CircuitState] = {p.name: _CircuitState() for p in self.providers}
        self._lock = threading.Lock()

    def _is_available(self, name: str) -> bool:
        with self._lock:
            state = self._states[name]
            return time.monotonic() >= state.opened_until

    def _record_success(self, name: str) -> None:
        with self._lock:
            state = self._states[name]
            state.failures = 0
            state.opened_until = 0.0

    def _record_failure(self, name: str) -> None:
        with self._lock:
            state = self._states[name]
            state.failures += 1
            if state.failures >= self.failure_threshold:
                state.opened_until = time.monotonic() + self.cooldown_seconds

    def generate(self, messages: Sequence[Message], config: LLMConfig | None = None) -> LLMResponse:
        errors: list[str] = []
        candidates = [p for p in self.providers if self._is_available(p.name)] or self.providers
        for provider in candidates:
            try:
                response = provider.generate(messages, config)
                self._record_success(provider.name)
                return response
            except LLMError as exc:
                self._record_failure(provider.name)
                errors.append(f"{provider.name}: {exc}")
        raise LLMError(f"All LLM providers failed: {'; '.join(errors)}", retryable=True)

    def stream(self, messages: Sequence[Message], config: LLMConfig | None = None) -> Iterator[StreamChunk]:
        errors: list[str] = []
        candidates = [p for p in self.providers if self._is_available(p.name)] or self.providers
        for provider in candidates:
            emitted = False
            try:
                for chunk in provider.stream(messages, config):
                    emitted = True
                    yield chunk
                self._record_success(provider.name)
                return
            except LLMError as exc:
                self._record_failure(provider.name)
                if emitted:
                    raise
                errors.append(f"{provider.name}: {exc}")
        raise LLMError(f"All streaming LLM providers failed: {'; '.join(errors)}", retryable=True)
