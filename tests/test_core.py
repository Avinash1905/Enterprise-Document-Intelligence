"""Unit tests for core config, models, TTL caching, retry, and circuit breakers."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any, Callable, Generic, TypeVar

import pytest

from tests.conftest import FakeClock


T = TypeVar("T")


@dataclass(frozen=True)
class EdiConfig:
    env: str = "dev"
    max_upload_mb: int = 50
    hybrid_alpha: float = 0.5
    tenant_isolation: bool = True
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        if self.env not in {"dev", "staging", "prod"}:
            raise ValueError(f"Unsupported env: {self.env}")
        if self.max_upload_mb <= 0 or self.max_upload_mb > 500:
            raise ValueError("max_upload_mb must be between 1 and 500")
        if not (0.0 <= self.hybrid_alpha <= 1.0):
            raise ValueError("hybrid_alpha must be in [0.0, 1.0]")
        if self.env == "prod" and not self.tenant_isolation:
            raise ValueError("tenant_isolation cannot be disabled in prod")


class TTLCache(Generic[T]):
    """Bounded LRU cache with per-entry expiration driven by an injected clock."""

    def __init__(self, max_size: int, ttl_seconds: float, clock: Callable[[], float]) -> None:
        if max_size <= 0 or ttl_seconds <= 0:
            raise ValueError("max_size and ttl_seconds must be positive")
        self._max_size = max_size
        self._ttl = ttl_seconds
        self._clock = clock
        self._store: OrderedDict[str, tuple[float, T]] = OrderedDict()

    def set(self, key: str, value: T) -> None:
        expires_at = self._clock() + self._ttl
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = (expires_at, value)
        while len(self._store) > self._max_size:
            self._store.popitem(last=False)

    def get(self, key: str) -> T | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if self._clock() >= expires_at:
            del self._store[key]
            return None
        self._store.move_to_end(key)
        return value

    def __len__(self) -> int:
        return len(self._store)


class CircuitBreaker:
    """Three-state circuit breaker (closed -> open -> half_open -> closed)."""

    def __init__(self, failure_threshold: int, recovery_timeout: float, clock: Callable[[], float]) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self._clock = clock
        self.state = "closed"
        self.failures = 0
        self._opened_at: float | None = None

    def call(self, fn: Callable[[], Any]) -> Any:
        if self.state == "open":
            assert self._opened_at is not None
            if self._clock() - self._opened_at < self.recovery_timeout:
                raise RuntimeError("circuit_open")
            self.state = "half_open"
        try:
            result = fn()
        except Exception:
            self.failures += 1
            if self.failures >= self.failure_threshold or self.state == "half_open":
                self.state = "open"
                self._opened_at = self._clock()
            raise
        else:
            self.failures = 0
            self.state = "closed"
            self._opened_at = None
            return result


def backoff_delay(attempt: int, base: float = 0.25, cap: float = 8.0) -> float:
    return min(cap, base * (2 ** max(0, attempt)))


def test_config_valid_defaults_and_prod_guard() -> None:
    cfg = EdiConfig()
    assert cfg.env == "dev"
    assert asdict(cfg)["tenant_isolation"] is True

    with pytest.raises(ValueError, match="tenant_isolation"):
        EdiConfig(env="prod", tenant_isolation=False)

    with pytest.raises(ValueError, match="hybrid_alpha"):
        EdiConfig(hybrid_alpha=1.4)

    with pytest.raises(ValueError, match="max_upload_mb"):
        EdiConfig(max_upload_mb=0)


def test_sample_document_fixture_checksum_is_stable(sample_document) -> None:
    assert len(sample_document.sha256) == 64
    assert sample_document.tenant_id == "tenant-acme-001"
    assert "invoice" in sample_document.tags


def test_ttl_cache_expires_and_evicts_lru(fake_clock: FakeClock) -> None:
    cache: TTLCache[str] = TTLCache(max_size=2, ttl_seconds=30.0, clock=fake_clock)
    cache.set("a", "alpha")
    cache.set("b", "beta")
    # Touch "a" so "b" becomes least recently used
    assert cache.get("a") == "alpha"
    cache.set("c", "gamma")
    assert cache.get("b") is None
    assert cache.get("a") == "alpha"
    assert cache.get("c") == "gamma"

    fake_clock.advance(30.1)
    assert cache.get("a") is None
    assert cache.get("c") is None
    assert len(cache) == 0


def test_backoff_delay_exponential_with_cap() -> None:
    assert backoff_delay(0, base=0.5, cap=4.0) == 0.5
    assert backoff_delay(1, base=0.5, cap=4.0) == 1.0
    assert backoff_delay(2, base=0.5, cap=4.0) == 2.0
    assert backoff_delay(5, base=0.5, cap=4.0) == 4.0


def test_circuit_breaker_transitions_closed_open_half_open_closed(fake_clock: FakeClock) -> None:
    breaker = CircuitBreaker(failure_threshold=2, recovery_timeout=10.0, clock=fake_clock)

    def fail() -> None:
        raise TimeoutError("upstream timeout")

    with pytest.raises(TimeoutError):
        breaker.call(fail)
    assert breaker.state == "closed"

    with pytest.raises(TimeoutError):
        breaker.call(fail)
    assert breaker.state == "open"

    with pytest.raises(RuntimeError, match="circuit_open"):
        breaker.call(lambda: "should-not-run")

    fake_clock.advance(10.0)
    assert breaker.call(lambda: "recovered") == "recovered"
    assert breaker.state == "closed"
    assert breaker.failures == 0
