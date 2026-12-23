"""Versioned prompt registry and token-budget context packer."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Mapping, Sequence

_VAR_PATTERN = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")
_WORD_PUNCT_PATTERN = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


class PromptTemplateError(ValueError):
    """Raised when a prompt template cannot be registered or rendered."""


@dataclass(frozen=True)
class PromptTemplate:
    """Immutable, fingerprinted prompt template using ``{{variable}}`` placeholders."""

    name: str
    version: str
    system: str
    user: str
    description: str = ""
    default_variables: Mapping[str, str] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def required_variables(self) -> frozenset[str]:
        """Return placeholder names required beyond ``default_variables``."""
        found = set(_VAR_PATTERN.findall(self.system))
        found.update(_VAR_PATTERN.findall(self.user))
        return frozenset(v for v in found if v not in self.default_variables)

    @property
    def fingerprint(self) -> str:
        """Stable SHA-256 content hash for reproducibility and auditability."""
        payload = f"{self.name}:{self.version}\n---\n{self.system}\n---\n{self.user}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def render(self, variables: Mapping[str, object]) -> tuple[str, str]:
        """Render ``(system, user)`` messages, raising if required variables are missing."""
        merged: dict[str, str] = {k: str(v) for k, v in self.default_variables.items()}
        merged.update({k: str(v) for k, v in variables.items()})

        missing = sorted(v for v in self.required_variables if v not in merged)
        if missing:
            raise PromptTemplateError(
                f"Template '{self.name}@{self.version}' missing variables: {', '.join(missing)}"
            )

        def _replace(match: re.Match[str]) -> str:
            return merged[match.group(1)]

        return _VAR_PATTERN.sub(_replace, self.system), _VAR_PATTERN.sub(_replace, self.user)


class PromptRegistry:
    """In-memory versioned registry for RAG prompt templates."""

    def __init__(self) -> None:
        self._templates: dict[str, dict[str, PromptTemplate]] = {}
        self._latest: dict[str, str] = {}

    def register(self, template: PromptTemplate, *, set_latest: bool = True) -> PromptTemplate:
        """Register a template version; rejects duplicate name+version with different content."""
        versions = self._templates.setdefault(template.name, {})
        existing = versions.get(template.version)
        if existing is not None and existing.fingerprint != template.fingerprint:
            raise PromptTemplateError(
                f"Conflicting template content for '{template.name}@{template.version}'"
            )
        versions[template.version] = template
        if set_latest or template.name not in self._latest:
            self._latest[template.name] = template.version
        return template

    def get(self, name: str, version: str | None = None) -> PromptTemplate:
        """Retrieve a specific template version or the latest version."""
        versions = self._templates.get(name)
        if not versions:
            raise PromptTemplateError(f"Unknown prompt template: '{name}'")
        target = version if version is not None else self._latest[name]
        template = versions.get(target)
        if template is None:
            raise PromptTemplateError(f"Unknown version '{target}' for template '{name}'")
        return template

    def list_templates(self) -> list[tuple[str, list[str], str]]:
        """Return ``(name, sorted_versions, latest_version)`` tuples."""
        return [
            (name, sorted(versions.keys()), self._latest[name])
            for name, versions in sorted(self._templates.items())
        ]


class TokenEstimator:
    """Fast heuristic token counter approximating subword (BPE) tokenization."""

    def __init__(self, chars_per_token: float = 4.0, overhead_per_chunk: int = 12) -> None:
        if chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive")
        self.chars_per_token = chars_per_token
        self.overhead_per_chunk = overhead_per_chunk

    def count(self, text: str) -> int:
        """Estimate token count for a string."""
        if not text:
            return 0
        char_est = math.ceil(len(text) / self.chars_per_token)
        pieces = _WORD_PUNCT_PATTERN.findall(text)
        piece_est = int(math.ceil(len(pieces) * 1.15))
        return max(1, max(char_est, piece_est))

    def truncate(self, text: str, max_tokens: int) -> str:
        """Truncate text near a token boundary without splitting mid-word when avoidable."""
        if max_tokens <= 0 or not text:
            return ""
        if self.count(text) <= max_tokens:
            return text
        approx_chars = int(max_tokens * self.chars_per_token)
        window = text[: max(1, min(len(text), approx_chars))]
        while window and self.count(window) > max_tokens:
            cut = int(len(window) * 0.85)
            window = window[:cut]
        if len(window) < len(text) and " " in window:
            boundary = window.rfind(" ")
            if boundary > len(window) * 0.6:
                window = window[:boundary]
        return window.rstrip() + " ..."


@dataclass(frozen=True)
class ContextChunk:
    """A retrieved document segment candidate for prompt packing."""

    chunk_id: str
    document_id: str
    text: str
    score: float
    title: str = ""
    page: int | None = None
    priority: int = 0
    updated_at: datetime | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    def token_set(self) -> frozenset[str]:
        """Normalized word tokens for near-duplicate detection."""
        return frozenset(w.lower() for w in re.findall(r"[A-Za-z0-9]{2,}", self.text))


@dataclass(frozen=True)
class PackedContext:
    """Result of packing context chunks into a token budget."""

    formatted_text: str
    included: tuple[ContextChunk, ...]
    citation_map: Mapping[str, ContextChunk]
    used_tokens: int
    budget_tokens: int
    dropped_count: int
    truncated_chunk_ids: tuple[str, ...]
    deduplicated_count: int


class ContextPacker:
    """Packs ranked document chunks into a strict token budget with deduplication."""

    def __init__(
        self,
        estimator: TokenEstimator | None = None,
        *,
        dedup_jaccard_threshold: float = 0.85,
        allow_truncate_last: bool = True,
        min_truncated_tokens: int = 40,
        recency_boost_days: float = 90.0,
        recency_weight: float = 0.05,
    ) -> None:
        self.estimator = estimator or TokenEstimator()
        self.dedup_jaccard_threshold = dedup_jaccard_threshold
        self.allow_truncate_last = allow_truncate_last
        self.min_truncated_tokens = min_truncated_tokens
        self.recency_boost_days = recency_boost_days
        self.recency_weight = recency_weight

    def _effective_rank(self, chunk: ContextChunk, now: datetime) -> tuple[int, float]:
        boost = 0.0
        if chunk.updated_at is not None and self.recency_boost_days > 0:
            ts = chunk.updated_at
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            age_days = max(0.0, (now - ts).total_seconds() / 86400.0)
            boost = self.recency_weight * math.exp(-age_days / self.recency_boost_days)
        return (chunk.priority, chunk.score + boost)

    @staticmethod
    def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
        if not a or not b:
            return 0.0
        inter = len(a & b)
        if inter == 0:
            return 0.0
        return inter / len(a | b)

    def _format_chunk(self, label: str, chunk: ContextChunk, text: str) -> str:
        header_parts = [f"[{label}]", f"doc={chunk.document_id}"]
        if chunk.title:
            header_parts.append(f'title="{chunk.title}"')
        if chunk.page is not None:
            header_parts.append(f"page={chunk.page}")
        header = " ".join(header_parts)
        return f"{header}\n{text.strip()}"

    def pack(
        self,
        chunks: Sequence[ContextChunk],
        max_context_tokens: int,
        *,
        reserved_tokens: int = 0,
        now: datetime | None = None,
    ) -> PackedContext:
        """Select, deduplicate, and format chunks without exceeding ``max_context_tokens``."""
        budget = max(0, max_context_tokens - max(0, reserved_tokens))
        if not chunks or budget == 0:
            return PackedContext("", (), {}, 0, budget, len(chunks), (), 0)

        ref_time = now or datetime.now(timezone.utc)
        ranked = sorted(
            chunks,
            key=lambda c: self._effective_rank(c, ref_time),
            reverse=True,
        )

        included: list[ContextChunk] = []
        blocks: list[str] = []
        citation_map: dict[str, ContextChunk] = {}
        seen_hashes: set[str] = set()
        seen_tokens: list[frozenset[str]] = []
        truncated_ids: list[str] = []
        dedup_count = 0
        dropped_count = 0
        used_tokens = 0

        for chunk in ranked:
            normalized = " ".join(chunk.text.lower().split())
            digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()
            if digest in seen_hashes:
                dedup_count += 1
                continue

            toks = chunk.token_set()
            if toks and any(
                self._jaccard(toks, prev) >= self.dedup_jaccard_threshold for prev in seen_tokens
            ):
                dedup_count += 1
                continue

            label = f"S{len(included) + 1}"
            block = self._format_chunk(label, chunk, chunk.text)
            cost = self.estimator.count(block) + self.estimator.overhead_per_chunk

            if used_tokens + cost <= budget:
                included.append(chunk)
                blocks.append(block)
                citation_map[label] = chunk
                seen_hashes.add(digest)
                seen_tokens.append(toks)
                used_tokens += cost
                continue

            remaining = budget - used_tokens - self.estimator.overhead_per_chunk
            if self.allow_truncate_last and remaining >= self.min_truncated_tokens:
                header_cost = self.estimator.count(self._format_chunk(label, chunk, ""))
                text_budget = remaining - header_cost
                if text_budget >= max(10, self.min_truncated_tokens // 2):
                    truncated_text = self.estimator.truncate(chunk.text, text_budget)
                    tblock = self._format_chunk(label, chunk, truncated_text)
                    tcost = self.estimator.count(tblock) + self.estimator.overhead_per_chunk
                    if used_tokens + tcost <= budget:
                        included.append(chunk)
                        blocks.append(tblock)
                        citation_map[label] = chunk
                        seen_hashes.add(digest)
                        seen_tokens.append(toks)
                        truncated_ids.append(chunk.chunk_id)
                        used_tokens += tcost
                        continue

            dropped_count += 1

        return PackedContext(
            formatted_text="\n\n".join(blocks),
            included=tuple(included),
            citation_map=citation_map,
            used_tokens=used_tokens,
            budget_tokens=budget,
            dropped_count=dropped_count,
            truncated_chunk_ids=tuple(truncated_ids),
            deduplicated_count=dedup_count,
        )


def default_registry() -> PromptRegistry:
    """Create a registry pre-populated with standard Enterprise Document Intelligence prompts."""
    registry = PromptRegistry()
    registry.register(
        PromptTemplate(
            name="rag.qa",
            version="1.0.0",
            description="Grounded enterprise Q&A requiring inline [S#] citations.",
            system=(
                "You are an Enterprise Document Intelligence assistant. Answer strictly using "
                "the provided context excerpts. Cite every factual claim inline using [S1], [S2], "
                "etc. If the context does not support an answer, state that clearly."
            ),
            user="Context:\n{{context}}\n\nQuestion: {{question}}\n\nAnswer with citations:",
        )
    )
    registry.register(
        PromptTemplate(
            name="rag.summarize",
            version="1.0.0",
            description="Structured executive summary with source attributions.",
            system=(
                "Summarize the key findings from the supplied document excerpts as concise "
                "bullet points. Attach [S#] citations to each bullet."
            ),
            user="Focus: {{focus}}\n\nContext:\n{{context}}\n\nSummary:",
            default_variables={"focus": "key facts, obligations, dates, and risks"},
        )
    )
    registry.register(
        PromptTemplate(
            name="rag.decompose",
            version="1.0.0",
            description="Multi-hop query decomposition prompt.",
            system=(
                "Break complex questions into up to {{max_hops}} independent, searchable "
                "sub-questions. Output one sub-question per line with no preamble."
            ),
            user="Question: {{question}}",
            default_variables={"max_hops": "3"},
        )
    )
    return registry
