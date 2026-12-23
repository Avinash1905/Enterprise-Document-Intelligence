"""End-to-end RAG answer synthesizer with multi-hop query planning and RRF fusion."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Iterator, Mapping, Protocol, Sequence, runtime_checkable

from .citations import CitationReport, CitationVerifier
from .llm import LLMConfig, LLMProvider, Message, Role, StreamChunk, UsageStats
from .prompts import ContextChunk, ContextPacker, PackedContext, PromptRegistry, default_registry


@runtime_checkable
class Retriever(Protocol):
    """Protocol for hybrid/vector/keyword document retrievers."""

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 8,
        filters: Mapping[str, object] | None = None,
    ) -> Sequence[ContextChunk]: ...


@dataclass(frozen=True)
class SubQuestion:
    """Single hop within a multi-hop retrieval plan."""

    index: int
    text: str
    rationale: str = ""


@dataclass(frozen=True)
class QueryPlan:
    """Execution plan produced by ``QueryDecomposer``."""

    original_query: str
    sub_questions: tuple[SubQuestion, ...]
    strategy: str  # single-hop | comparative | multi-part | temporal


@dataclass(frozen=True)
class RAGRequest:
    """Input payload for a RAG synthesis invocation."""

    query: str
    top_k: int = 8
    max_context_tokens: int = 3000
    reserved_output_tokens: int = 512
    prompt_name: str = "rag.qa"
    prompt_version: str | None = None
    filters: Mapping[str, object] = field(default_factory=dict)
    enable_multi_hop: bool = True
    max_hops: int = 3
    llm_config: LLMConfig | None = None


@dataclass(frozen=True)
class RAGResult:
    """Complete synthesized answer with citations, plan, usage, and stage timings."""

    query: str
    answer: str
    citation_report: CitationReport
    plan: QueryPlan
    packed_context: PackedContext
    prompt_fingerprint: str
    provider: str
    model: str
    usage: UsageStats
    timings_ms: Mapping[str, float]


@dataclass(frozen=True)
class RAGStreamEvent:
    """Event yielded while streaming a RAG answer."""

    event_type: str  # plan | delta | report
    data: object


_COMPARATIVE_RE = re.compile(
    r"compare\s+(.+?)\s+(?:and|vs\.?|versus|with)\s+(.+?)(?:\?|$)", re.IGNORECASE
)
_TEMPORAL_RE = re.compile(
    r"(.+?)\s+(?:between|from)\s+(\d{4})\s+(?:and|to)\s+(\d{4})", re.IGNORECASE
)
_CONJUNCTION_SPLIT = re.compile(r"\b(?:and also|additionally|furthermore|;)\b", re.IGNORECASE)


class QueryDecomposer:
    """Deterministic multi-hop query planner avoiding extra LLM latency for common patterns."""

    def __init__(self, *, max_hops: int = 3) -> None:
        self.max_hops = max(1, max_hops)

    def plan(self, query: str, *, max_hops: int | None = None) -> QueryPlan:
        limit = max(1, max_hops or self.max_hops)
        cleaned = " ".join(query.strip().split())
        if not cleaned or limit == 1:
            return QueryPlan(
                original_query=cleaned,
                sub_questions=(SubQuestion(0, cleaned, "direct retrieval"),),
                strategy="single-hop",
            )

        cmp_match = _COMPARATIVE_RE.search(cleaned)
        if cmp_match:
            left = cmp_match.group(1).strip(" ?,.")
            right = cmp_match.group(2).strip(" ?,.")
            hops = [
                SubQuestion(0, f"Key facts and metrics about {left}", "comparative left entity"),
                SubQuestion(1, f"Key facts and metrics about {right}", "comparative right entity"),
            ]
            if limit >= 3:
                hops.append(SubQuestion(2, cleaned, "direct comparison context"))
            return QueryPlan(cleaned, tuple(hops[:limit]), "comparative")

        temp_match = _TEMPORAL_RE.search(cleaned)
        if temp_match:
            topic = temp_match.group(1).strip(" ?,.")
            start_yr, end_yr = temp_match.group(2), temp_match.group(3)
            hops = [
                SubQuestion(0, f"{topic} in {start_yr}", "temporal start anchor"),
                SubQuestion(1, f"{topic} in {end_yr}", "temporal end anchor"),
            ]
            if limit >= 3:
                hops.append(SubQuestion(2, cleaned, "temporal delta context"))
            return QueryPlan(cleaned, tuple(hops[:limit]), "temporal")

        parts = [p.strip(" ?.") for p in _CONJUNCTION_SPLIT.split(cleaned) if len(p.strip()) >= 8]
        if len(parts) > 1:
            hops = [SubQuestion(i, part, "conjunction clause") for i, part in enumerate(parts[:limit])]
            return QueryPlan(cleaned, tuple(hops), "multi-part")

        return QueryPlan(
            original_query=cleaned,
            sub_questions=(SubQuestion(0, cleaned, "direct retrieval"),),
            strategy="single-hop",
        )


class ReciprocalRankFuser:
    """Combines ranked chunk lists across hops using Reciprocal Rank Fusion (RRF)."""

    def __init__(self, *, k: int = 60) -> None:
        self.k = max(1, k)

    def fuse(
        self,
        result_lists: Sequence[Sequence[ContextChunk]],
        *,
        top_k: int | None = None,
    ) -> list[ContextChunk]:
        scores: dict[str, float] = {}
        best_chunk: dict[str, ContextChunk] = {}

        for results in result_lists:
            for rank, chunk in enumerate(results, start=1):
                scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (self.k + rank)
                prev = best_chunk.get(chunk.chunk_id)
                if prev is None or chunk.score > prev.score:
                    best_chunk[chunk.chunk_id] = chunk

        ordered_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)
        if top_k is not None:
            ordered_ids = ordered_ids[: max(0, top_k)]

        fused: list[ContextChunk] = []
        for cid in ordered_ids:
            c = best_chunk[cid]
            fused.append(
                ContextChunk(
                    chunk_id=c.chunk_id,
                    document_id=c.document_id,
                    text=c.text,
                    score=round(scores[cid], 6),
                    title=c.title,
                    page=c.page,
                    priority=c.priority,
                    updated_at=c.updated_at,
                    metadata={**c.metadata, "original_score": c.score},
                )
            )
        return fused


class RAGPipeline:
    """Coordinates query planning, multi-hop retrieval, packing, synthesis, and verification."""

    def __init__(
        self,
        retriever: Retriever,
        llm: LLMProvider,
        *,
        registry: PromptRegistry | None = None,
        packer: ContextPacker | None = None,
        decomposer: QueryDecomposer | None = None,
        fuser: ReciprocalRankFuser | None = None,
        verifier: CitationVerifier | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.registry = registry or default_registry()
        self.packer = packer or ContextPacker()
        self.decomposer = decomposer or QueryDecomposer()
        self.fuser = fuser or ReciprocalRankFuser()
        self.verifier = verifier or CitationVerifier()

    def _prepare(
        self, request: RAGRequest
    ) -> tuple[QueryPlan, PackedContext, list[Message], str, dict[str, float]]:
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        if request.enable_multi_hop:
            plan = self.decomposer.plan(request.query, max_hops=request.max_hops)
        else:
            plan = QueryPlan(
                request.query,
                (SubQuestion(0, request.query, "single-hop disabled"),),
                "single-hop",
            )
        timings["plan_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        t1 = time.perf_counter()
        hop_results: list[Sequence[ContextChunk]] = []
        per_hop_k = max(request.top_k, 4)
        for hop in plan.sub_questions:
            hop_results.append(
                self.retriever.retrieve(
                    hop.text,
                    top_k=per_hop_k,
                    filters=request.filters or None,
                )
            )
        fused = self.fuser.fuse(hop_results, top_k=request.top_k * 2)
        timings["retrieve_ms"] = round((time.perf_counter() - t1) * 1000.0, 2)

        t2 = time.perf_counter()
        template = self.registry.get(request.prompt_name, request.prompt_version)
        packed = self.packer.pack(
            fused,
            request.max_context_tokens,
            reserved_tokens=request.reserved_output_tokens + 128,
        )
        system_prompt, user_prompt = template.render(
            {"context": packed.formatted_text or "(no relevant context found)", "question": request.query}
        )
        messages = [
            Message(role=Role.SYSTEM, content=system_prompt),
            Message(role=Role.USER, content=user_prompt),
        ]
        timings["pack_ms"] = round((time.perf_counter() - t2) * 1000.0, 2)
        return plan, packed, messages, template.fingerprint, timings

    def answer(self, request: RAGRequest) -> RAGResult:
        """Execute full non-streaming RAG synthesis and return verified result."""
        plan, packed, messages, fingerprint, timings = self._prepare(request)

        t3 = time.perf_counter()
        response = self.llm.generate(messages, request.llm_config)
        timings["generate_ms"] = round((time.perf_counter() - t3) * 1000.0, 2)

        t4 = time.perf_counter()
        report = self.verifier.verify(response.content, packed.citation_map)
        timings["verify_ms"] = round((time.perf_counter() - t4) * 1000.0, 2)
        timings["total_ms"] = round(sum(timings.values()), 2)

        return RAGResult(
            query=request.query,
            answer=response.content,
            citation_report=report,
            plan=plan,
            packed_context=packed,
            prompt_fingerprint=fingerprint,
            provider=response.provider,
            model=response.model,
            usage=response.usage,
            timings_ms=timings,
        )

    def stream_answer(self, request: RAGRequest) -> Iterator[RAGStreamEvent]:
        """Yield plan metadata, incremental text deltas, and final citation report."""
        plan, packed, messages, _fingerprint, _timings = self._prepare(request)
        yield RAGStreamEvent(event_type="plan", data=plan)

        buffer: list[str] = []
        for chunk in self.llm.stream(messages, request.llm_config):
            assert isinstance(chunk, StreamChunk)
            if chunk.delta:
                buffer.append(chunk.delta)
                yield RAGStreamEvent(event_type="delta", data=chunk.delta)

        full_text = "".join(buffer)
        report = self.verifier.verify(full_text, packed.citation_map)
        yield RAGStreamEvent(event_type="report", data=report)
