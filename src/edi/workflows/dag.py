"""DAG execution engine with Kahn topological sorting, wave parallelism, and state machine."""

from __future__ import annotations

import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping


class TaskState(str, Enum):
    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    RETRYING = "retrying"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"


_ALLOWED_TRANSITIONS: dict[TaskState, frozenset[TaskState]] = {
    TaskState.PENDING: frozenset({TaskState.READY, TaskState.SKIPPED}),
    TaskState.READY: frozenset({TaskState.RUNNING, TaskState.SKIPPED}),
    TaskState.RUNNING: frozenset({TaskState.SUCCEEDED, TaskState.RETRYING, TaskState.FAILED}),
    TaskState.RETRYING: frozenset({TaskState.RUNNING, TaskState.FAILED}),
    TaskState.SUCCEEDED: frozenset(),
    TaskState.FAILED: frozenset(),
    TaskState.SKIPPED: frozenset(),
}


class InvalidStateTransitionError(RuntimeError):
    """Raised when a task attempts an illegal state machine transition."""


class CycleError(ValueError):
    """Raised when a DAG contains a dependency cycle or unknown dependency."""


def validate_transition(current: TaskState, target: TaskState) -> None:
    if target not in _ALLOWED_TRANSITIONS[current]:
        raise InvalidStateTransitionError(f"Cannot transition task from {current.value} to {target.value}")


TaskHandler = Callable[[Mapping[str, Any]], Any]


@dataclass(frozen=True)
class TaskNode:
    """Single node inside an execution DAG."""

    task_id: str
    handler: TaskHandler
    dependencies: frozenset[str] = frozenset()
    max_retries: int = 1
    retry_delay_seconds: float = 0.05
    allow_upstream_failure: bool = False
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass
class TaskResult:
    """Execution outcome and state history for a single DAG node."""

    task_id: str
    state: TaskState
    attempts: int = 0
    output: Any = None
    error: str | None = None
    duration_ms: float = 0.0
    history: list[TaskState] = field(default_factory=lambda: [TaskState.PENDING])

    def transition(self, new_state: TaskState) -> None:
        validate_transition(self.state, new_state)
        self.state = new_state
        self.history.append(new_state)


@dataclass(frozen=True)
class DAGRunResult:
    """Summary of executing an entire DAG."""

    dag_id: str
    succeeded: bool
    results: Mapping[str, TaskResult]
    waves: tuple[tuple[str, ...], ...]
    total_duration_ms: float

    def outputs(self) -> dict[str, Any]:
        return {tid: res.output for tid, res in self.results.items() if res.state == TaskState.SUCCEEDED}


class DAG:
    """Directed acyclic graph of dependent workflow tasks."""

    def __init__(self, dag_id: str) -> None:
        self.dag_id = dag_id
        self._nodes: dict[str, TaskNode] = {}

    def add_task(self, node: TaskNode) -> "DAG":
        if node.task_id in self._nodes:
            raise ValueError(f"Duplicate task_id: '{node.task_id}'")
        self._nodes[node.task_id] = node
        return self

    @property
    def nodes(self) -> Mapping[str, TaskNode]:
        return self._nodes

    def validate(self) -> list[list[str]]:
        """Verify dependencies and return topologically ordered parallel execution waves."""
        for node in self._nodes.values():
            missing = node.dependencies - self._nodes.keys()
            if missing:
                raise CycleError(
                    f"Task '{node.task_id}' depends on unknown tasks: {sorted(missing)}"
                )

        in_degree: dict[str, int] = {tid: len(node.dependencies) for tid, node in self._nodes.items()}
        dependents: dict[str, list[str]] = {tid: [] for tid in self._nodes}
        for node in self._nodes.values():
            for dep in node.dependencies:
                dependents[dep].append(node.task_id)

        ready = deque(sorted(tid for tid, deg in in_degree.items() if deg == 0))
        waves: list[list[str]] = []
        visited = 0

        while ready:
            wave = list(ready)
            ready.clear()
            waves.append(wave)
            next_wave: list[str] = []
            for tid in wave:
                visited += 1
                for child in dependents[tid]:
                    in_degree[child] -= 1
                    if in_degree[child] == 0:
                        next_wave.append(child)
            ready.extend(sorted(next_wave))

        if visited != len(self._nodes):
            remaining = sorted(tid for tid, deg in in_degree.items() if deg > 0)
            raise CycleError(f"DAG '{self.dag_id}' contains a dependency cycle involving: {remaining}")
        return waves

    def topological_order(self) -> list[str]:
        return [tid for wave in self.validate() for tid in wave]


class DAGExecutor:
    """Executes validated DAGs wave-by-wave with bounded thread-pool parallelism."""

    def __init__(self, *, max_workers: int = 4) -> None:
        self.max_workers = max(1, max_workers)

    def _run_node(self, node: TaskNode, upstream_outputs: Mapping[str, Any], result: TaskResult) -> TaskResult:
        start = time.perf_counter()
        result.transition(TaskState.READY)
        result.transition(TaskState.RUNNING)

        total_attempts = max(1, 1 + node.max_retries)
        last_exc: Exception | None = None

        for attempt in range(1, total_attempts + 1):
            result.attempts = attempt
            if attempt > 1:
                result.transition(TaskState.RUNNING)
            try:
                result.output = node.handler(upstream_outputs)
                result.transition(TaskState.SUCCEEDED)
                result.duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
                return result
            except Exception as exc:
                last_exc = exc
                if attempt < total_attempts:
                    result.transition(TaskState.RETRYING)
                    if node.retry_delay_seconds > 0:
                        time.sleep(node.retry_delay_seconds * attempt)

        result.error = f"{type(last_exc).__name__}: {last_exc}" if last_exc else "Unknown failure"
        result.transition(TaskState.FAILED)
        result.duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return result

    def execute(
        self,
        dag: DAG,
        *,
        initial_context: Mapping[str, Any] | None = None,
    ) -> DAGRunResult:
        run_start = time.perf_counter()
        waves = dag.validate()
        results: dict[str, TaskResult] = {
            tid: TaskResult(task_id=tid, state=TaskState.PENDING) for tid in dag.nodes
        }
        shared_outputs: dict[str, Any] = dict(initial_context or {})

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for wave in waves:
                runnable: list[TaskNode] = []
                for tid in wave:
                    node = dag.nodes[tid]
                    upstream_bad = any(
                        results[dep].state in {TaskState.FAILED, TaskState.SKIPPED}
                        for dep in node.dependencies
                    )
                    if upstream_bad and not node.allow_upstream_failure:
                        res = results[tid]
                        res.error = "Skipped due to upstream failure"
                        res.transition(TaskState.SKIPPED)
                    else:
                        runnable.append(node)

                if not runnable:
                    continue

                snapshot = dict(shared_outputs)
                futures = {
                    pool.submit(self._run_node, node, snapshot, results[node.task_id]): node.task_id
                    for node in runnable
                }
                for fut in as_completed(futures):
                    res = fut.result()
                    if res.state == TaskState.SUCCEEDED:
                        shared_outputs[res.task_id] = res.output

        all_ok = all(r.state == TaskState.SUCCEEDED for r in results.values())
        return DAGRunResult(
            dag_id=dag.dag_id,
            succeeded=all_ok,
            results=results,
            waves=tuple(tuple(w) for w in waves),
            total_duration_ms=round((time.perf_counter() - run_start) * 1000.0, 2),
        )
