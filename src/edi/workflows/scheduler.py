"""SLA-aware scheduler, minimal cron matcher, and concurrent batch orchestrator with callbacks."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Generic, Sequence, TypeVar

T = TypeVar("T")
R = TypeVar("R")


def _cron_field_matches(expr: str, value: int, minimum: int, maximum: int) -> bool:
    for part in expr.split(","):
        part = part.strip()
        if part == "*":
            return True
        if part.startswith("*/"):
            step = int(part[2:])
            if step > 0 and (value - minimum) % step == 0:
                return True
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo <= value <= hi and minimum <= value <= maximum:
                return True
            continue
        if int(part) == value:
            return True
    return False


def cron_matches(expression: str, dt: datetime) -> bool:
    """Evaluate whether ``dt`` matches a standard 5-field cron expression (m h dom mon dow)."""
    fields = expression.split()
    if len(fields) != 5:
        raise ValueError(f"Cron expression must have 5 fields, got {len(fields)}: '{expression}'")
    minute, hour, dom, month, dow = fields
    py_dow = (dt.weekday() + 1) % 7  # 0=Sunday .. 6=Saturday
    return (
        _cron_field_matches(minute, dt.minute, 0, 59)
        and _cron_field_matches(hour, dt.hour, 0, 23)
        and _cron_field_matches(dom, dt.day, 1, 31)
        and _cron_field_matches(month, dt.month, 1, 12)
        and _cron_field_matches(dow, py_dow, 0, 6)
    )


@dataclass(frozen=True)
class SLAPolicy:
    """Latency/freshness SLA expectations for a scheduled workflow."""

    max_duration_seconds: float
    max_staleness_seconds: float | None = None


@dataclass(frozen=True)
class SLABreachEvent:
    """Emitted when a scheduled task exceeds its duration or freshness SLA."""

    schedule_id: str
    breach_type: str  # duration | staleness | error
    measured_seconds: float
    threshold_seconds: float
    detail: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class ScheduledTask:
    """Registered recurring task managed by ``SLAScheduler``."""

    schedule_id: str
    callback: Callable[[], Any]
    cron: str | None = None
    interval_seconds: float | None = None
    sla: SLAPolicy | None = None
    enabled: bool = True
    last_run_at: datetime | None = None
    last_duration_seconds: float = 0.0
    run_count: int = 0
    error_count: int = 0


class SLAScheduler:
    """Tracks due cron/interval tasks, invokes them, and emits SLA breach callbacks."""

    def __init__(
        self,
        *,
        on_breach: Callable[[SLABreachEvent], None] | None = None,
    ) -> None:
        self._tasks: dict[str, ScheduledTask] = {}
        self.on_breach = on_breach
        self.breaches: list[SLABreachEvent] = []

    def register(self, task: ScheduledTask) -> None:
        if task.cron is None and task.interval_seconds is None:
            raise ValueError("ScheduledTask must define either 'cron' or 'interval_seconds'")
        self._tasks[task.schedule_id] = task

    def _emit_breach(self, event: SLABreachEvent) -> None:
        self.breaches.append(event)
        if self.on_breach is not None:
            self.on_breach(event)

    def is_due(self, task: ScheduledTask, now: datetime) -> bool:
        if not task.enabled:
            return False
        if task.cron is not None:
            if not cron_matches(task.cron, now):
                return False
            if task.last_run_at is None:
                return True
            return (task.last_run_at.year, task.last_run_at.month, task.last_run_at.day, task.last_run_at.hour, task.last_run_at.minute) != (
                now.year, now.month, now.day, now.hour, now.minute
            )
        if task.interval_seconds is not None:
            if task.last_run_at is None:
                return True
            elapsed = (now - task.last_run_at).total_seconds()
            return elapsed >= task.interval_seconds
        return False

    def tick(self, *, now: datetime | None = None) -> list[str]:
        """Run all tasks due at ``now`` and check SLA compliance."""
        ref = now or datetime.now(timezone.utc)
        executed: list[str] = []

        for task in self._tasks.values():
            if task.sla and task.sla.max_staleness_seconds is not None and task.last_run_at is not None:
                staleness = (ref - task.last_run_at).total_seconds()
                if staleness > task.sla.max_staleness_seconds:
                    self._emit_breach(
                        SLABreachEvent(
                            schedule_id=task.schedule_id,
                            breach_type="staleness",
                            measured_seconds=round(staleness, 3),
                            threshold_seconds=task.sla.max_staleness_seconds,
                            detail="Task exceeded maximum staleness window",
                            timestamp=ref,
                        )
                    )

            if not self.is_due(task, ref):
                continue

            start = time.perf_counter()
            try:
                task.callback()
            except Exception as exc:
                task.error_count += 1
                self._emit_breach(
                    SLABreachEvent(
                        schedule_id=task.schedule_id,
                        breach_type="error",
                        measured_seconds=round(time.perf_counter() - start, 3),
                        threshold_seconds=0.0,
                        detail=f"{type(exc).__name__}: {exc}",
                        timestamp=ref,
                    )
                )
            finally:
                duration = time.perf_counter() - start
                task.last_duration_seconds = round(duration, 4)
                task.last_run_at = ref
                task.run_count += 1
                executed.append(task.schedule_id)

                if task.sla and duration > task.sla.max_duration_seconds:
                    self._emit_breach(
                        SLABreachEvent(
                            schedule_id=task.schedule_id,
                            breach_type="duration",
                            measured_seconds=round(duration, 3),
                            threshold_seconds=task.sla.max_duration_seconds,
                            detail="Execution time exceeded duration SLA",
                            timestamp=ref,
                        )
                    )
        return executed


@dataclass(frozen=True)
class BatchProgress:
    """Snapshot supplied to progress callbacks during batch orchestration."""

    batch_id: str
    completed: int
    succeeded: int
    failed: int
    total: int

    @property
    def percent(self) -> float:
        return round((self.completed / self.total) * 100.0, 2) if self.total else 100.0


@dataclass(frozen=True)
class BatchResult(Generic[R]):
    """Outcome of processing a batch of items."""

    batch_id: str
    total: int
    succeeded: tuple[tuple[int, R], ...]
    failures: tuple[tuple[int, str], ...]
    duration_ms: float

    @property
    def all_succeeded(self) -> bool:
        return not self.failures


class BatchOrchestrator:
    """Processes large document batches in bounded parallel chunks with callbacks."""

    def __init__(
        self,
        *,
        max_workers: int = 4,
        chunk_size: int = 25,
    ) -> None:
        self.max_workers = max(1, max_workers)
        self.chunk_size = max(1, chunk_size)

    def run(
        self,
        batch_id: str,
        items: Sequence[T],
        worker: Callable[[T], R],
        *,
        on_progress: Callable[[BatchProgress], None] | None = None,
        on_error: Callable[[int, T, Exception], None] | None = None,
        fail_fast: bool = False,
    ) -> BatchResult[R]:
        start = time.perf_counter()
        total = len(items)
        succeeded: list[tuple[int, R]] = []
        failures: list[tuple[int, str]] = []
        completed = 0

        if total == 0:
            return BatchResult(batch_id, 0, (), (), 0.0)

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for offset in range(0, total, self.chunk_size):
                chunk = items[offset : offset + self.chunk_size]
                futures = {pool.submit(worker, item): (offset + i, item) for i, item in enumerate(chunk)}
                aborted = False
                for fut in as_completed(futures):
                    idx, item = futures[fut]
                    try:
                        res = fut.result()
                        succeeded.append((idx, res))
                    except Exception as exc:
                        failures.append((idx, f"{type(exc).__name__}: {exc}"))
                        if on_error is not None:
                            on_error(idx, item, exc)
                        if fail_fast:
                            aborted = True
                    finally:
                        completed += 1
                        if on_progress is not None:
                            on_progress(
                                BatchProgress(
                                    batch_id=batch_id,
                                    completed=completed,
                                    succeeded=len(succeeded),
                                    failed=len(failures),
                                    total=total,
                                )
                            )
                if aborted:
                    break

        succeeded.sort(key=lambda pair: pair[0])
        failures.sort(key=lambda pair: pair[0])
        return BatchResult(
            batch_id=batch_id,
            total=total,
            succeeded=tuple(succeeded),
            failures=tuple(failures),
            duration_ms=round((time.perf_counter() - start) * 1000.0, 2),
        )
