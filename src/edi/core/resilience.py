"""Retry policies, backoff calculation, circuit breaker, and bulkhead primitives."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
import functools
import random
import threading
import time
from typing import Any, ParamSpec, TypeVar

from edi.core.exceptions import CircuitOpenError, EDIError, RetryExhaustedError

__all__ = [
    "BackoffStrategy",
    "Bulkhead",
    "CircuitBreaker",
    "CircuitBreakerConfig",
    "CircuitBreakerSnapshot",
    "CircuitState",
    "ResilienceExecutor",
    "RetryPolicy",
    "RetryState",
    "compute_delay",
    "retry",
    "retry_call",
]

P = ParamSpec("P")
R = TypeVar("R")


class BackoffStrategy(StrEnum):
    """Supported retry delay progression algorithms."""

    CONSTANT = "constant"
    LINEAR = "linear"
    EXPONENTIAL = "exponential"
    EXPONENTIAL_JITTER = "exponential_jitter"


class CircuitState(StrEnum):
    """Finite state machine states for :class:`CircuitBreaker`."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Configuration governing retry attempts and delay backoff."""

    max_attempts: int = 3
    base_delay_seconds: float = 0.25
    max_delay_seconds: float = 30.0
    multiplier: float = 2.0
    jitter_ratio: float = 0.2
    strategy: BackoffStrategy = BackoffStrategy.EXPONENTIAL_JITTER
    retryable_exceptions: tuple[type[BaseException], ...] = (
        EDIError,
        ConnectionError,
        TimeoutError,
        OSError,
    )
    should_retry: Callable[[BaseException], bool] | None = None

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("RetryPolicy.max_attempts must be >= 1")
        if self.base_delay_seconds < 0:
            raise ValueError("RetryPolicy.base_delay_seconds must be >= 0")
        if self.max_delay_seconds < self.base_delay_seconds:
            raise ValueError("RetryPolicy.max_delay_seconds must be >= base_delay_seconds")
        if self.multiplier < 1.0:
            raise ValueError("RetryPolicy.multiplier must be >= 1.0")
        if not 0.0 <= self.jitter_ratio <= 1.0:
            raise ValueError("RetryPolicy.jitter_ratio must be in [0.0, 1.0]")

    def is_retryable(self, exc: BaseException) -> bool:
        """Determine whether ``exc`` qualifies for another retry attempt."""
        if self.should_retry is not None:
            return self.should_retry(exc)
        if isinstance(exc, EDIError):
            return exc.retryable
        return isinstance(exc, self.retryable_exceptions)


@dataclass(slots=True)
class RetryState:
    """Mutable progress snapshot passed to optional retry hooks."""

    attempt: int
    max_attempts: int
    last_exception: BaseException | None = None
    total_sleep_seconds: float = 0.0
    delays: list[float] = field(default_factory=list)


def compute_delay(
    attempt: int,
    policy: RetryPolicy,
    *,
    rng: random.Random | None = None,
) -> float:
    """Calculate the sleep delay after the given 1-indexed failed attempt."""
    if attempt < 1:
        raise ValueError("attempt must be >= 1")
    if policy.strategy is BackoffStrategy.CONSTANT:
        raw = policy.base_delay_seconds
    elif policy.strategy is BackoffStrategy.LINEAR:
        raw = policy.base_delay_seconds * attempt
    else:
        raw = policy.base_delay_seconds * (policy.multiplier ** (attempt - 1))

    capped = min(raw, policy.max_delay_seconds)
    if policy.strategy is BackoffStrategy.EXPONENTIAL_JITTER and policy.jitter_ratio > 0:
        generator = rng or random
        delta = capped * policy.jitter_ratio
        capped = max(0.0, min(policy.max_delay_seconds, capped + generator.uniform(-delta, delta)))
    return capped


def retry_call(
    func: Callable[[], R],
    policy: RetryPolicy | None = None,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
    on_retry: Callable[[RetryState, float], None] | None = None,
    rng: random.Random | None = None,
) -> R:
    """Execute ``func`` according to ``policy`` until success or exhaustion."""
    active_policy = policy or RetryPolicy()
    state = RetryState(attempt=0, max_attempts=active_policy.max_attempts)

    for attempt in range(1, active_policy.max_attempts + 1):
        state.attempt = attempt
        try:
            return func()
        except BaseException as exc:
            state.last_exception = exc
            if not active_policy.is_retryable(exc):
                raise
            if attempt >= active_policy.max_attempts:
                raise RetryExhaustedError(
                    f"Operation failed after {attempt} attempt(s): {exc}",
                    cause=exc,
                    details={
                        "attempts": attempt,
                        "total_sleep_seconds": round(state.total_sleep_seconds, 4),
                    },
                ) from exc
            delay = compute_delay(attempt, active_policy, rng=rng)
            state.delays.append(delay)
            state.total_sleep_seconds += delay
            if on_retry is not None:
                on_retry(state, delay)
            if delay > 0:
                sleep_fn(delay)

    raise AssertionError("Unreachable retry loop exit")


def retry(
    policy: RetryPolicy | None = None,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
    on_retry: Callable[[RetryState, float], None] | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator wrapping a callable with :func:`retry_call`."""
    active_policy = policy or RetryPolicy()

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            return retry_call(
                lambda: func(*args, **kwargs),
                active_policy,
                sleep_fn=sleep_fn,
                on_retry=on_retry,
            )

        return wrapper

    return decorator


@dataclass(frozen=True, slots=True)
class CircuitBreakerConfig:
    """Threshold and timeout settings for :class:`CircuitBreaker`."""

    failure_threshold: int = 5
    success_threshold: int = 2
    recovery_timeout_seconds: float = 30.0
    counted_exceptions: tuple[type[BaseException], ...] = (
        EDIError,
        ConnectionError,
        TimeoutError,
        OSError,
    )

    def __post_init__(self) -> None:
        if self.failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if self.success_threshold < 1:
            raise ValueError("success_threshold must be >= 1")
        if self.recovery_timeout_seconds <= 0:
            raise ValueError("recovery_timeout_seconds must be > 0")


@dataclass(frozen=True, slots=True)
class CircuitBreakerSnapshot:
    """Point-in-time diagnostic view of a circuit breaker."""

    name: str
    state: CircuitState
    failure_count: int
    success_count: int
    opened_at: float | None
    total_rejected: int


class CircuitBreaker:
    """Thread-safe circuit breaker guarding flaky external dependencies."""

    def __init__(
        self,
        name: str,
        config: CircuitBreakerConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self.config = config or CircuitBreakerConfig()
        self._clock = clock
        self._lock = threading.Lock()
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._success_count = 0
        self._opened_at: float | None = None
        self._total_rejected = 0

    def _maybe_transition_to_half_open(self) -> None:
        if (
            self._state is CircuitState.OPEN
            and self._opened_at is not None
            and (self._clock() - self._opened_at) >= self.config.recovery_timeout_seconds
        ):
            self._state = CircuitState.HALF_OPEN
            self._success_count = 0
            self._failure_count = 0

    @property
    def state(self) -> CircuitState:
        with self._lock:
            self._maybe_transition_to_half_open()
            return self._state

    def snapshot(self) -> CircuitBreakerSnapshot:
        with self._lock:
            self._maybe_transition_to_half_open()
            return CircuitBreakerSnapshot(
                name=self.name,
                state=self._state,
                failure_count=self._failure_count,
                success_count=self._success_count,
                opened_at=self._opened_at,
                total_rejected=self._total_rejected,
            )

    def reset(self) -> None:
        with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._success_count = 0
            self._opened_at = None

    def before_call(self) -> None:
        with self._lock:
            self._maybe_transition_to_half_open()
            if self._state is CircuitState.OPEN:
                self._total_rejected += 1
                remaining = 0.0
                if self._opened_at is not None:
                    remaining = max(
                        0.0,
                        self.config.recovery_timeout_seconds - (self._clock() - self._opened_at),
                    )
                raise CircuitOpenError(
                    f"Circuit breaker '{self.name}' is open",
                    details={"breaker": self.name, "retry_after_seconds": round(remaining, 3)},
                )

    def record_success(self) -> None:
        with self._lock:
            if self._state is CircuitState.HALF_OPEN:
                self._success_count += 1
                if self._success_count >= self.config.success_threshold:
                    self._state = CircuitState.CLOSED
                    self._failure_count = 0
                    self._success_count = 0
                    self._opened_at = None
            elif self._state is CircuitState.CLOSED:
                self._failure_count = 0

    def record_failure(self, exc: BaseException) -> None:
        if not isinstance(exc, self.config.counted_exceptions):
            return
        with self._lock:
            if self._state is CircuitState.HALF_OPEN:
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()
                self._success_count = 0
                return
            self._failure_count += 1
            if self._failure_count >= self.config.failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()

    def call(self, func: Callable[[], R]) -> R:
        self.before_call()
        try:
            result = func()
        except BaseException as exc:
            self.record_failure(exc)
            raise
        else:
            self.record_success()
            return result


class Bulkhead:
    """Concurrency limiter preventing slow dependencies from exhausting worker threads."""

    def __init__(self, max_concurrent: int, *, acquire_timeout_seconds: float = 0.0) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")
        self.max_concurrent = max_concurrent
        self.acquire_timeout_seconds = acquire_timeout_seconds
        self._semaphore = threading.BoundedSemaphore(max_concurrent)

    def call(self, func: Callable[[], R]) -> R:
        acquired = self._semaphore.acquire(
            blocking=self.acquire_timeout_seconds > 0,
            timeout=self.acquire_timeout_seconds if self.acquire_timeout_seconds > 0 else -1,
        )
        if not acquired:
            raise CircuitOpenError(
                "Bulkhead concurrency limit reached",
                details={"max_concurrent": self.max_concurrent},
            )
        try:
            return func()
        finally:
            self._semaphore.release()


class ResilienceExecutor:
    """Compose optional bulkhead, circuit breaker, and retry policies around a call."""

    def __init__(
        self,
        *,
        retry_policy: RetryPolicy | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        bulkhead: Bulkhead | None = None,
    ) -> None:
        self.retry_policy = retry_policy
        self.circuit_breaker = circuit_breaker
        self.bulkhead = bulkhead

    def execute(self, func: Callable[[], R]) -> R:
        def wrapped() -> R:
            target = func
            if self.circuit_breaker is not None:
                cb = self.circuit_breaker
                prev = target
                target = lambda: cb.call(prev)  # noqa: E731
            if self.bulkhead is not None:
                bh = self.bulkhead
                prev_bh = target
                target = lambda: bh.call(prev_bh)  # noqa: E731
            return target()

        if self.retry_policy is not None:
            return retry_call(wrapped, self.retry_policy)
        return wrapped()
