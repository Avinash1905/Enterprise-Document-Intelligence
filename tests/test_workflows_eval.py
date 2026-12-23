"""Unit tests for DAG workflow scheduling, job queues, and evaluation metrics."""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass, field

import pytest


def topo_sort_dag(edges: dict[str, list[str]]) -> list[str]:
    """Return topological order for node -> dependency list mapping."""
    indegree: dict[str, int] = {node: 0 for node in edges}
    dependents: dict[str, list[str]] = {node: [] for node in edges}
    for node, deps in edges.items():
        for dep in deps:
            if dep not in indegree:
                indegree[dep] = 0
                dependents[dep] = []
            dependents[dep].append(node)
            indegree[node] += 1

    queue = deque(sorted(n for n, deg in indegree.items() if deg == 0))
    order: list[str] = []
    while queue:
        current = queue.popleft()
        order.append(current)
        for nxt in sorted(dependents[current]):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)

    if len(order) != len(indegree):
        raise ValueError("Workflow graph contains a cycle")
    return order


@dataclass(order=True)
class QueueJob:
    priority: int
    seq: int
    job_id: str = field(compare=False)
    attempts: int = field(default=0, compare=False)
    max_attempts: int = field(default=3, compare=False)


class RetryQueue:
    def __init__(self) -> None:
        self._heap: list[QueueJob] = []
        self._seq = 0
        self.dead_letters: list[QueueJob] = []

    def push(self, job_id: str, *, priority: int = 10, max_attempts: int = 3) -> None:
        self._seq += 1
        heapq.heappush(self._heap, QueueJob(priority, self._seq, job_id, 0, max_attempts))

    def pop(self) -> QueueJob | None:
        return heapq.heappop(self._heap) if self._heap else None

    def record_failure(self, job: QueueJob) -> str:
        job.attempts += 1
        if job.attempts >= job.max_attempts:
            self.dead_letters.append(job)
            return "dead_letter"
        self._seq += 1
        heapq.heappush(self._heap, QueueJob(job.priority + 1, self._seq, job.job_id, job.attempts, job.max_attempts))
        return "retried"


def test_topo_sort_dag_respects_dependencies() -> None:
    dag = {
        "ingest": [],
        "ocr": ["ingest"],
        "parse": ["ocr"],
        "pii": ["ocr"],
        "index": ["parse", "pii"],
    }
    order = topo_sort_dag(dag)
    assert order.index("ingest") < order.index("ocr")
    assert order.index("ocr") < order.index("parse")
    assert order.index("ocr") < order.index("pii")
    assert order.index("parse") < order.index("index")
    assert order.index("pii") < order.index("index")


def test_topo_sort_dag_rejects_cycles() -> None:
    cyclic = {"a": ["c"], "b": ["a"], "c": ["b"]}
    with pytest.raises(ValueError, match="cycle"):
        topo_sort_dag(cyclic)


def test_retry_queue_orders_by_priority_and_moves_to_dlq() -> None:
    q = RetryQueue()
    q.push("low-job", priority=20, max_attempts=2)
    q.push("high-job", priority=1, max_attempts=2)

    first = q.pop()
    assert first is not None and first.job_id == "high-job"
    assert q.record_failure(first) == "retried"

    retry = q.pop()
    assert retry is not None and retry.job_id == "high-job"
    assert q.record_failure(retry) == "dead_letter"
    assert [j.job_id for j in q.dead_letters] == ["high-job"]


def test_eval_retrieval_and_benchmark_regression_gate() -> None:
    retrieval = pytest.importorskip("edi.eval.retrieval_metrics")
    benchmark = pytest.importorskip("edi.eval.benchmark")

    assert retrieval.precision_at_k(["d1", "d2", "d3"], {"d1", "d3"}, k=2) == pytest.approx(0.5)
    assert retrieval.recall_at_k(["d1", "d2", "d3"], {"d1", "d3"}, k=2) == pytest.approx(0.5)
    assert retrieval.reciprocal_rank(["d2", "d1"], {"d1"}) == pytest.approx(0.5)
    assert retrieval.ndcg_at_k(["d1", "d2"], {"d1": 3.0, "d2": 1.0}, k=2) == pytest.approx(1.0)

    corpus, cases = benchmark.generate_synthetic_dataset(num_cases=6)
    runner = benchmark.BenchmarkRunner(
        benchmark.make_lexical_retriever(corpus),
        benchmark.make_extractive_generator(),
        k=3,
    )
    snapshot = runner.run(cases, name="ci-smoke")
    verdict = benchmark.check_regression_gate(snapshot)
    assert verdict.passed is True
    assert verdict.violations == ()
