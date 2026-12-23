"""Async priority job queue, idempotency tracking, worker pool, and dead-letter queue."""

from __future__ import annotations

import asyncio
import heapq
import inspect
import secrets
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Mapping


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    RETRY_SCHEDULED = "retry_scheduled"
    DEAD_LETTERED = "dead_lettered"


@dataclass
class Job:
    """Unit of asynchronous background work."""

    job_id: str
    job_type: str
    payload: Mapping[str, Any]
    priority: int = 5  # Lower number = higher priority
    max_attempts: int = 3
    attempts: int = 0
    status: JobStatus = JobStatus.QUEUED
    idempotency_key: str | None = None
    created_at: float = field(default_factory=time.time)
    available_at: float = field(default_factory=time.time)
    last_error: str | None = None
    result: Any = None


@dataclass(frozen=True)
class DeadLetterEntry:
    """Record of a job that exhausted all retries."""

    job_id: str
    job_type: str
    payload: Mapping[str, Any]
    attempts: int
    error: str
    failed_at: float


class DeadLetterQueue:
    """Stores terminally failed jobs for inspection and manual replay."""

    def __init__(self, *, max_size: int = 1000) -> None:
        self._entries: list[DeadLetterEntry] = []
        self.max_size = max_size

    def push(self, job: Job, error: str) -> DeadLetterEntry:
        entry = DeadLetterEntry(
            job_id=job.job_id,
            job_type=job.job_type,
            payload=dict(job.payload),
            attempts=job.attempts,
            error=error,
            failed_at=time.time(),
        )
        if len(self._entries) >= self.max_size:
            self._entries.pop(0)
        self._entries.append(entry)
        return entry

    def list_entries(self, *, job_type: str | None = None) -> list[DeadLetterEntry]:
        if job_type is None:
            return list(self._entries)
        return [e for e in self._entries if e.job_type == job_type]

    def pop_for_replay(self, job_id: str) -> DeadLetterEntry | None:
        for idx, entry in enumerate(self._entries):
            if entry.job_id == job_id:
                return self._entries.pop(idx)
        return None

    def __len__(self) -> int:
        return len(self._entries)


class PriorityJobQueue:
    """In-memory async priority queue supporting delayed availability and idempotency."""

    def __init__(self, *, dlq: DeadLetterQueue | None = None) -> None:
        self._heap: list[tuple[int, int, str]] = []
        self._jobs: dict[str, Job] = {}
        self._idempotency: dict[str, str] = {}
        self._seq = 0
        self.dlq = dlq or DeadLetterQueue()
        self._cond = asyncio.Condition()

    async def enqueue(
        self,
        job_type: str,
        payload: Mapping[str, Any],
        *,
        priority: int = 5,
        delay_seconds: float = 0.0,
        max_attempts: int = 3,
        idempotency_key: str | None = None,
    ) -> Job:
        async with self._cond:
            if idempotency_key and idempotency_key in self._idempotency:
                return self._jobs[self._idempotency[idempotency_key]]

            job_id = f"job_{secrets.token_hex(6)}"
            now = time.time()
            job = Job(
                job_id=job_id,
                job_type=job_type,
                payload=dict(payload),
                priority=priority,
                max_attempts=max(1, max_attempts),
                idempotency_key=idempotency_key,
                created_at=now,
                available_at=now + max(0.0, delay_seconds),
            )
            self._jobs[job_id] = job
            if idempotency_key:
                self._idempotency[idempotency_key] = job_id
            heapq.heappush(self._heap, (priority, self._seq, job_id))
            self._seq += 1
            self._cond.notify()
            return job

    async def dequeue(self, *, timeout: float = 0.25) -> Job | None:
        deadline = time.monotonic() + timeout
        async with self._cond:
            while True:
                now = time.time()
                deferred: list[tuple[int, int, str]] = []
                found: Job | None = None
                while self._heap:
                    item = heapq.heappop(self._heap)
                    job = self._jobs[item[2]]
                    if job.available_at <= now:
                        job.status = JobStatus.RUNNING
                        job.attempts += 1
                        found = job
                        break
                    deferred.append(item)
                for item in deferred:
                    heapq.heappush(self._heap, item)
                if found is not None:
                    return found

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                try:
                    await asyncio.wait_for(self._cond.wait(), timeout=min(remaining, 0.1))
                except asyncio.TimeoutError:
                    if time.monotonic() >= deadline:
                        return None

    async def ack(self, job: Job, result: Any = None) -> None:
        async with self._cond:
            job.status = JobStatus.SUCCEEDED
            job.result = result

    async def fail(self, job: Job, error: str, *, base_backoff_seconds: float = 0.05) -> None:
        async with self._cond:
            job.last_error = error
            if job.attempts < job.max_attempts:
                delay = base_backoff_seconds * (2 ** max(0, job.attempts - 1))
                job.status = JobStatus.RETRY_SCHEDULED
                job.available_at = time.time() + delay
                heapq.heappush(self._heap, (job.priority, self._seq, job.job_id))
                self._seq += 1
                self._cond.notify()
            else:
                job.status = JobStatus.DEAD_LETTERED
                self.dlq.push(job, error)

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def stats(self) -> dict[str, int]:
        counts = {s.value: 0 for s in JobStatus}
        for job in self._jobs.values():
            counts[job.status.value] += 1
        counts["pending_heap"] = len(self._heap)
        counts["dlq_size"] = len(self.dlq)
        return counts

    async def replay_dead_letter(self, job_id: str) -> Job | None:
        entry = self.dlq.pop_for_replay(job_id)
        if entry is None:
            return None
        return await self.enqueue(entry.job_type, entry.payload, priority=1)


JobHandler = Callable[[Job], Any | Awaitable[Any]]


class WorkerPool:
    """Asyncio worker pool draining a ``PriorityJobQueue`` with graceful shutdown."""

    def __init__(
        self,
        queue: PriorityJobQueue,
        *,
        concurrency: int = 4,
        base_backoff_seconds: float = 0.05,
    ) -> None:
        self.queue = queue
        self.concurrency = max(1, concurrency)
        self.base_backoff_seconds = base_backoff_seconds
        self._handlers: dict[str, JobHandler] = {}
        self._stop_event = asyncio.Event()
        self._tasks: list[asyncio.Task[None]] = []
        self.processed = 0
        self.failed = 0

    def register(self, job_type: str, handler: JobHandler) -> None:
        self._handlers[job_type] = handler

    async def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            job = await self.queue.dequeue(timeout=0.1)
            if job is None:
                continue
            handler = self._handlers.get(job.job_type)
            if handler is None:
                await self.queue.fail(job, f"No handler registered for '{job.job_type}'")
                self.failed += 1
                continue
            try:
                outcome = handler(job)
                if inspect.isawaitable(outcome):
                    outcome = await outcome
                await self.queue.ack(job, outcome)
                self.processed += 1
            except Exception as exc:
                await self.queue.fail(
                    job,
                    f"{type(exc).__name__}: {exc}",
                    base_backoff_seconds=self.base_backoff_seconds,
                )
                self.failed += 1

    async def start(self) -> None:
        self._stop_event.clear()
        self._tasks = [
            asyncio.create_task(self._worker_loop(), name=f"edi-worker-{i}")
            for i in range(self.concurrency)
        ]

    async def stop(self, *, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if not self._tasks:
            return
        await asyncio.wait(self._tasks, timeout=timeout)
        self._tasks.clear()
