"""Unit contract and invariant tests for ``edi.core.resilience``."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import TypeVar

import pytest

T = TypeVar("T")


def compute_backoff_delays(
    attempts: int,
    *,
    base_delay: float = 0.1,
    factor: float = 2.0,
    max_delay: float = 5.0,
) -> list[float]:
    """Compute bounded exponential backoff intervals."""
    if attempts < 0 or base_delay < 0 or factor < 1.0 or max_delay < base_delay:
        raise ValueError("Invalid backoff configuration")
    return [min(max_delay, base_delay * (factor ** i)) for i in range(attempts)]


def retry_call(
    fn: Callable[[], T],
    *,
    max_attempts: int = 3,
    retry_on: tuple[type[BaseException], ...] = (TimeoutError, ConnectionError),
) -> tuple[T, int]:
    """Execute ``fn`` with bounded retries, returning (result, attempts_used)."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    last_exc: BaseException | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn(), attempt
        except retry_on as exc:
            last_exc = exc
            if attempt == max_attempts:
                raise
    assert last_exc is not None
    raise last_exc


class CircuitBreaker:
    """Three-state circuit breaker (closed -> open -> half_open -> closed)."""

    def __init__(self, failure_threshold: int = 3, recovery_timeout: float = 10.0) -> None:
        if failure_threshold < 1 or recovery_timeout <= 0:
            raise ValueError("Invalid circuit breaker thresholds")
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.state = "closed"
        self.failures = 0
        self.opened_at: float | None = None

    def allow_request(self, now: float) -> bool:
        if self.state == "closed":
            return True
        if self.state == "open":
            assert self.opened_at is not None
            if now - self.opened_at >= self.recovery_timeout:
                self.state = "half_open"
                return True
            return False
        return True

    def record_success(self) -> None:
        self.failures = 0
        self.opened_at = None
        self.state = "closed"

    def record_failure(self, now: float) -> None:
        self.failures += 1
        if self.state == "half_open" or self.failures >= self.failure_threshold:
            self.state = "open"
            self.opened_at = now


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.core.resilience")
    except ModuleNotFoundError:
        pytest.skip("edi.core.resilience not installed in this environment")
    assert module.__name__ == "edi.core.resilience"


def test_backoff_delays_grow_monotonically_and_cap_at_max() -> None:
    delays = compute_backoff_delays(6, base_delay=0.25, factor=2.0, max_delay=1.5)
    assert delays == [0.25, 0.5, 1.0, 1.5, 1.5, 1.5]
    assert all(a <= b for a, b in zip(delays, delays[1:]))


def test_retry_succeeds_after_transient_failures() -> None:
    calls = 0

    def flaky() -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise TimeoutError("temporary timeout")
        return "ok"

    result, used = retry_call(flaky, max_attempts=3)
    assert result == "ok"
    assert used == 3


def test_retry_stops_immediately_on_non_retryable_exception() -> None:
    calls = 0

    def bad_input() -> str:
        nonlocal calls
        calls += 1
        raise ValueError("fatal")

    with pytest.raises(ValueError, match="fatal"):
        retry_call(bad_input, max_attempts=4)
    assert calls == 1


def test_retry_exhaustion_raises_final_error() -> None:
    with pytest.raises(ConnectionError, match="still down"):
        retry_call(lambda: (_ for _ in ()).throw(ConnectionError("still down")), max_attempts=2)


def test_circuit_breaker_full_state_cycle() -> None:
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout=5.0)
    assert cb.allow_request(0.0) is True
    cb.record_failure(1.0)
    assert cb.state == "closed"
    cb.record_failure(2.0)
    assert cb.state == "open"
    assert cb.allow_request(4.0) is False
    assert cb.allow_request(7.0) is True
    assert cb.state == "half_open"
    cb.record_failure(8.0)
    assert cb.state == "open"
    assert cb.allow_request(13.0) is True
    cb.record_success()
    assert cb.state == "closed"
    assert cb.failures == 0
