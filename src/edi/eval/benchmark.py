"""Synthetic benchmark harness and CI regression gate for EDI."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from edi.eval.rag_eval import ContextChunk, RagSample, evaluate_rag_response
from edi.eval.retrieval_metrics import QueryRanking, evaluate_retrieval_batch


@dataclass(frozen=True)
class BenchmarkCase:
    """Single benchmark test case pairing retrieval labels and RAG answer input."""

    case_id: str
    query: str
    relevant_doc_ids: frozenset[str]
    expected_answer: str
    domain: str = "general"


@dataclass(frozen=True)
class BenchmarkThresholds:
    """Hard floor metrics and allowed regression delta relative to a baseline."""

    min_mrr: float = 0.70
    min_ndcg_at_k: float = 0.65
    min_recall_at_k: float = 0.75
    min_faithfulness: float = 0.75
    min_citation_precision: float = 0.90
    max_p95_latency_ms: float = 500.0
    max_regression_delta: float = 0.03


@dataclass(frozen=True)
class BenchmarkSnapshot:
    """Serializable summary produced by a benchmark run."""

    name: str
    k: int
    case_count: int
    mrr: float
    ndcg_at_k: float
    recall_at_k: float
    precision_at_k: float
    mean_faithfulness: float
    mean_relevance: float
    mean_citation_precision: float
    p50_latency_ms: float
    p95_latency_ms: float
    timestamp_epoch: float
    metadata: dict[str, str] = field(default_factory=dict)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(asdict(self), indent=indent, sort_keys=True)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json(), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "BenchmarkSnapshot":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


@dataclass(frozen=True)
class GateCheckResult:
    """Pass/fail regression gate verdict with human-readable violations."""

    passed: bool
    violations: tuple[str, ...]
    deltas: dict[str, float]


RetrieverFn = Callable[[str, int], Sequence[ContextChunk]]
GeneratorFn = Callable[[str, Sequence[ContextChunk]], str]


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = math.ceil((pct / 100.0) * len(ordered)) - 1
    idx = max(0, min(len(ordered) - 1, idx))
    return float(ordered[idx])


def generate_synthetic_dataset(
    num_cases: int = 12,
) -> tuple[list[ContextChunk], list[BenchmarkCase]]:
    """Build a deterministic synthetic enterprise document corpus and query set."""
    if num_cases <= 0:
        raise ValueError("num_cases must be positive")
    topics = (
        ("billing", "Invoice payment terms require net 30 settlement after receipt."),
        ("security", "AES-256 encryption protects documents at rest across tenant buckets."),
        ("legal", "Mutual confidentiality obligations remain active for five calendar years."),
        ("hr", "Remote employees receive a quarterly stipend for workspace ergonomics."),
        ("compliance", "Audit logs are retained immutably for seven years for SOX reviews."),
        ("ops", "Primary ingestion workers retry transient timeouts using exponential backoff."),
    )
    corpus: list[ContextChunk] = []
    cases: list[BenchmarkCase] = []
    for i in range(num_cases):
        domain, statement = topics[i % len(topics)]
        doc_id = f"doc-{domain}-{i:03d}"
        chunk_id = f"{doc_id}-c0"
        text = (
            f"Policy record {i:03d} ({domain}): {statement} "
            f"Escalation owner is team-{domain}-lead under standard SLA revision {1 + (i % 3)}."
        )
        corpus.append(
            ContextChunk(
                chunk_id=chunk_id,
                document_id=doc_id,
                text=text,
                metadata={"domain": domain},
            )
        )
        cases.append(
            BenchmarkCase(
                case_id=f"case-{i:03d}",
                query=f"What does {domain} policy record {i:03d} state about SLA owner?",
                relevant_doc_ids=frozenset({doc_id}),
                expected_answer=f"{statement} Owner is team-{domain}-lead.",
                domain=domain,
            )
        )
    return corpus, cases


def make_lexical_retriever(corpus: Sequence[ContextChunk]) -> RetrieverFn:
    """Create a simple token-overlap retriever over an in-memory corpus."""

    def retrieve(query: str, k: int) -> list[ContextChunk]:
        q_terms = {w.strip("?.!,:;").lower() for w in query.split() if len(w) > 2}
        scored: list[tuple[float, ContextChunk]] = []
        for chunk in corpus:
            c_terms = {w.strip("?.!,:;()").lower() for w in chunk.text.split()}
            overlap = len(q_terms & c_terms) / float(max(len(q_terms), 1))
            scored.append((overlap, chunk))
        scored.sort(key=lambda pair: (-pair[0], pair[1].chunk_id))
        return [
            ContextChunk(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                text=c.text,
                score=s,
                metadata=dict(c.metadata),
            )
            for s, c in scored[:k]
        ]

    return retrieve


def make_extractive_generator() -> GeneratorFn:
    """Create a deterministic extractive answer generator with inline citations."""

    def generate(query: str, contexts: Sequence[ContextChunk]) -> str:
        if not contexts:
            return "No supporting documents were retrieved for this question."
        top = contexts[0]
        return f"{top.text} [{top.chunk_id}]"

    return generate


class BenchmarkRunner:
    """Executes retrieval + RAG evaluations and captures latency percentiles."""

    def __init__(
        self,
        retriever: RetrieverFn,
        generator: GeneratorFn,
        *,
        k: int = 5,
    ) -> None:
        if k <= 0:
            raise ValueError("k must be positive")
        self.retriever = retriever
        self.generator = generator
        self.k = k

    def run(
        self,
        cases: Sequence[BenchmarkCase],
        *,
        name: str = "edi-benchmark",
        metadata: dict[str, str] | None = None,
    ) -> BenchmarkSnapshot:
        rankings: list[QueryRanking] = []
        faithfulness_scores: list[float] = []
        relevance_scores: list[float] = []
        citation_precisions: list[float] = []
        latencies_ms: list[float] = []

        for case in cases:
            start = time.perf_counter()
            contexts = list(self.retriever(case.query, self.k))
            answer = self.generator(case.query, contexts)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            latencies_ms.append(elapsed_ms)

            retrieved_doc_ids = tuple(c.document_id or c.chunk_id for c in contexts)
            rankings.append(
                QueryRanking(
                    query_id=case.case_id,
                    retrieved_ids=retrieved_doc_ids,
                    relevant=case.relevant_doc_ids,
                    query_text=case.query,
                )
            )
            rag_result = evaluate_rag_response(
                RagSample(
                    sample_id=case.case_id,
                    question=case.query,
                    answer=answer,
                    contexts=tuple(contexts),
                    expected_answer=case.expected_answer,
                )
            )
            faithfulness_scores.append(rag_result.faithfulness)
            relevance_scores.append(rag_result.answer_relevance)
            citation_precisions.append(rag_result.citation_precision)

        retrieval = evaluate_retrieval_batch(rankings, k=self.k)
        count = float(len(cases)) or 1.0
        return BenchmarkSnapshot(
            name=name,
            k=self.k,
            case_count=len(cases),
            mrr=retrieval.mrr,
            ndcg_at_k=retrieval.ndcg_at_k,
            recall_at_k=retrieval.recall_at_k,
            precision_at_k=retrieval.precision_at_k,
            mean_faithfulness=sum(faithfulness_scores) / count,
            mean_relevance=sum(relevance_scores) / count,
            mean_citation_precision=sum(citation_precisions) / count,
            p50_latency_ms=_percentile(latencies_ms, 50.0),
            p95_latency_ms=_percentile(latencies_ms, 95.0),
            timestamp_epoch=time.time(),
            metadata=dict(metadata or {}),
        )


def check_regression_gate(
    candidate: BenchmarkSnapshot,
    thresholds: BenchmarkThresholds | None = None,
    baseline: BenchmarkSnapshot | None = None,
) -> GateCheckResult:
    """Validate candidate snapshot against static thresholds and optional baseline."""
    rules = thresholds or BenchmarkThresholds()
    violations: list[str] = []
    deltas: dict[str, float] = {}

    checks = (
        ("mrr", candidate.mrr, rules.min_mrr),
        ("ndcg_at_k", candidate.ndcg_at_k, rules.min_ndcg_at_k),
        ("recall_at_k", candidate.recall_at_k, rules.min_recall_at_k),
        ("mean_faithfulness", candidate.mean_faithfulness, rules.min_faithfulness),
        ("mean_citation_precision", candidate.mean_citation_precision, rules.min_citation_precision),
    )
    for metric_name, actual, minimum in checks:
        if actual < minimum:
            violations.append(f"{metric_name}={actual:.4f} < min={minimum:.4f}")

    if candidate.p95_latency_ms > rules.max_p95_latency_ms:
        violations.append(
            f"p95_latency_ms={candidate.p95_latency_ms:.2f} > max={rules.max_p95_latency_ms:.2f}"
        )

    if baseline is not None:
        tracked = ("mrr", "ndcg_at_k", "recall_at_k", "mean_faithfulness", "mean_citation_precision")
        for metric_name in tracked:
            diff = getattr(candidate, metric_name) - getattr(baseline, metric_name)
            deltas[metric_name] = round(diff, 6)
            if diff < -rules.max_regression_delta:
                violations.append(
                    f"{metric_name} regressed by {abs(diff):.4f} "
                    f"(allowed {rules.max_regression_delta:.4f})"
                )

    return GateCheckResult(
        passed=not violations,
        violations=tuple(violations),
        deltas=deltas,
    )
