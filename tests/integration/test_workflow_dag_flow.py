"""Integration tests for DAG workflow scheduling, retries, and failure propagation."""

from __future__ import annotations

import unittest
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class DagNode:
    """Single task node in a document processing DAG."""

    node_id: str
    handler: Callable[[dict[str, Any]], Any]
    depends_on: tuple[str, ...] = ()
    max_retries: int = 0


@dataclass
class DagRunResult:
    """Outcome summary produced by executing a DAG."""

    order: list[str] = field(default_factory=list)
    outputs: dict[str, Any] = field(default_factory=dict)
    attempts: dict[str, int] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)


class DagExecutor:
    """Topological DAG executor supporting per-node retries and skip propagation."""

    def __init__(self, nodes: list[DagNode]) -> None:
        self._nodes = {n.node_id: n for n in nodes}
        if len(self._nodes) != len(nodes):
            raise ValueError("duplicate node_id detected")
        for node in nodes:
            for dep in node.depends_on:
                if dep not in self._nodes:
                    raise ValueError(f"unknown dependency '{dep}' on node '{node.node_id}'")

    def topological_order(self) -> list[str]:
        indegree: dict[str, int] = {nid: 0 for nid in self._nodes}
        children: dict[str, list[str]] = {nid: [] for nid in self._nodes}
        for node in self._nodes.values():
            for dep in node.depends_on:
                children[dep].append(node.node_id)
                indegree[node.node_id] += 1
        queue = deque(sorted(nid for nid, deg in indegree.items() if deg == 0))
        order: list[str] = []
        while queue:
            current = queue.popleft()
            order.append(current)
            for child in sorted(children[current]):
                indegree[child] -= 1
                if indegree[child] == 0:
                    queue.append(child)
        if len(order) != len(self._nodes):
            raise ValueError("workflow DAG contains a cycle")
        return order

    def run(self, initial_context: dict[str, Any] | None = None) -> DagRunResult:
        order = self.topological_order()
        result = DagRunResult(order=order)
        context: dict[str, Any] = dict(initial_context or {})
        failed_or_skipped: set[str] = set()

        for node_id in order:
            node = self._nodes[node_id]
            if any(dep in failed_or_skipped for dep in node.depends_on):
                result.skipped.append(node_id)
                failed_or_skipped.add(node_id)
                continue
            last_error: str | None = None
            for attempt in range(1, node.max_retries + 2):
                result.attempts[node_id] = attempt
                try:
                    output = node.handler(dict(context))
                    result.outputs[node_id] = output
                    context[node_id] = output
                    last_error = None
                    break
                except Exception as exc:  # noqa: BLE001
                    last_error = str(exc)
            if last_error is not None:
                result.failed[node_id] = last_error
                failed_or_skipped.add(node_id)
        return result


class TestWorkflowDagFlow(unittest.TestCase):
    """End-to-end validation of DAG ordering, retries, and error isolation."""

    def test_pipeline_executes_with_retry_recovery(self) -> None:
        state = {"ocr_calls": 0}

        def ingest(ctx: dict[str, Any]) -> str:
            return f"raw:{ctx['doc_id']}"

        def ocr(ctx: dict[str, Any]) -> str:
            state["ocr_calls"] += 1
            if state["ocr_calls"] == 1:
                raise RuntimeError("transient timeout")
            return f"text({ctx['ingest']})"

        def chunk(ctx: dict[str, Any]) -> list[str]:
            return [ctx["ocr"], "summary"]

        def index(ctx: dict[str, Any]) -> int:
            return len(ctx["chunk"])

        executor = DagExecutor(
            [
                DagNode("index", index, depends_on=("chunk",)),
                DagNode("ocr", ocr, depends_on=("ingest",), max_retries=2),
                DagNode("chunk", chunk, depends_on=("ocr",)),
                DagNode("ingest", ingest),
            ]
        )
        res = executor.run({"doc_id": "inv-42"})
        self.assertEqual(res.order, ["ingest", "ocr", "chunk", "index"])
        self.assertEqual(res.attempts["ocr"], 2)
        self.assertEqual(res.outputs["index"], 2)
        self.assertEqual(res.failed, {})
        self.assertEqual(res.skipped, [])

    def test_failure_skips_downstream_but_runs_independent_branch(self) -> None:
        def boom(_: dict[str, Any]) -> None:
            raise ValueError("corrupt PDF")

        executor = DagExecutor(
            [
                DagNode("parse", boom),
                DagNode("embed", lambda ctx: ctx["parse"], depends_on=("parse",)),
                DagNode("metrics", lambda _: "recorded"),
            ]
        )
        res = executor.run()
        self.assertIn("parse", res.failed)
        self.assertEqual(res.skipped, ["embed"])
        self.assertEqual(res.outputs["metrics"], "recorded")

    def test_cycle_detection_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "cycle"):
            DagExecutor(
                [
                    DagNode("a", lambda _: 1, depends_on=("b",)),
                    DagNode("b", lambda _: 2, depends_on=("a",)),
                ]
            ).topological_order()


if __name__ == "__main__":
    unittest.main()
