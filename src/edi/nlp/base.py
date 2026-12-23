"""Core interfaces, annotation schema, and pipeline runner for EDI NLP."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


class NLPError(Exception):
    """Base exception for NLP processing errors."""


class StageError(NLPError):
    """Raised when a pipeline stage fails during execution."""

    def __init__(self, stage_name: str, message: str, cause: Exception | None = None) -> None:
        self.stage_name = stage_name
        self.cause = cause
        super().__init__(f"[{stage_name}] {message}")


@dataclass(frozen=True, slots=True)
class TextSpan:
    """Half-open character offset span ``[start, end)`` within a document."""

    start: int
    end: int
    text: str = ""

    def __post_init__(self) -> None:
        if self.start < 0:
            raise ValueError(f"Span start must be non-negative, got {self.start}")
        if self.end < self.start:
            raise ValueError(f"Span end ({self.end}) cannot precede start ({self.start})")

    @property
    def length(self) -> int:
        """Character length of the span."""
        return self.end - self.start

    def overlaps(self, other: TextSpan) -> bool:
        """Return True if this span overlaps with ``other``."""
        if self.length == 0 or other.length == 0:
            return False
        return self.start < other.end and other.start < self.end

    def contains(self, other: TextSpan) -> bool:
        """Return True if ``other`` is wholly contained within this span."""
        return self.start <= other.start and other.end <= self.end

    def slice_from(self, source: str) -> str:
        """Extract the substring represented by this span from ``source``."""
        validate_span_bounds(self, len(source))
        return source[self.start : self.end]


@dataclass(frozen=True, slots=True)
class Annotation:
    """Generic span-anchored annotation attached to a document."""

    kind: str
    label: str
    span: TextSpan
    confidence: float = 1.0
    source: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.kind:
            raise ValueError("Annotation kind must be non-empty")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"Confidence must be within [0, 1], got {self.confidence}")


@dataclass(frozen=True, slots=True)
class Entity:
    """Named entity mention with optional canonical knowledge-base link."""

    text: str
    label: str
    span: TextSpan
    confidence: float = 1.0
    canonical_id: str | None = None
    canonical_name: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"Entity confidence must be within [0, 1], got {self.confidence}")

    def to_annotation(self, source: str = "ner") -> Annotation:
        """Convert this entity into a generic :class:`Annotation`."""
        meta = dict(self.attributes)
        if self.canonical_id is not None:
            meta["canonical_id"] = self.canonical_id
        if self.canonical_name is not None:
            meta["canonical_name"] = self.canonical_name
        return Annotation(
            kind="entity",
            label=self.label,
            span=self.span,
            confidence=self.confidence,
            source=source,
            metadata=meta,
        )


@dataclass(frozen=True, slots=True)
class ClassificationLabel:
    """Predicted document class label with probability/confidence score."""

    name: str
    confidence: float
    taxonomy_path: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("ClassificationLabel name must be non-empty")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"Label confidence must be within [0, 1], got {self.confidence}")


@dataclass(slots=True)
class DocumentView:
    """Mutable working representation of a document moving through NLP stages."""

    doc_id: str
    text: str
    language: str = "en"
    metadata: dict[str, Any] = field(default_factory=dict)
    annotations: list[Annotation] = field(default_factory=list)
    entities: list[Entity] = field(default_factory=list)
    labels: list[ClassificationLabel] = field(default_factory=list)
    sections: list[tuple[str, TextSpan]] = field(default_factory=list)

    def add_annotation(self, annotation: Annotation) -> None:
        """Validate bounds and attach an annotation to this document."""
        validate_span_bounds(annotation.span, len(self.text))
        self.annotations.append(annotation)

    def add_entity(self, entity: Entity) -> None:
        """Validate bounds and attach an entity to this document."""
        validate_span_bounds(entity.span, len(self.text))
        self.entities.append(entity)

    def annotations_by_kind(self, kind: str) -> list[Annotation]:
        """Return annotations matching ``kind`` sorted by start offset."""
        matches = [ann for ann in self.annotations if ann.kind == kind]
        return sorted(matches, key=lambda a: (a.span.start, a.span.end))

    def entities_by_label(self, label: str) -> list[Entity]:
        """Return entities matching ``label`` sorted by start offset."""
        matches = [ent for ent in self.entities if ent.label == label]
        return sorted(matches, key=lambda e: (e.span.start, e.span.end))

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of this document view."""
        return {
            "doc_id": self.doc_id,
            "language": self.language,
            "char_count": len(self.text),
            "annotation_count": len(self.annotations),
            "entity_count": len(self.entities),
            "labels": [
                {
                    "name": lbl.name,
                    "confidence": round(lbl.confidence, 4),
                    "taxonomy_path": list(lbl.taxonomy_path),
                }
                for lbl in self.labels
            ],
            "metadata": dict(self.metadata),
        }


@dataclass(slots=True)
class NLPContext:
    """Shared execution context propagated across pipeline stages."""

    request_id: str = ""
    tenant_id: str = ""
    config: dict[str, Any] = field(default_factory=dict)
    shared_state: dict[str, Any] = field(default_factory=dict)
    fail_fast: bool = True


@dataclass(frozen=True, slots=True)
class StageResult:
    """Telemetry recorded for a single pipeline stage invocation."""

    stage_name: str
    elapsed_ms: float
    succeeded: bool
    error: str | None = None


@dataclass(slots=True)
class PipelineMetrics:
    """Aggregated telemetry for a full pipeline run."""

    stage_results: list[StageResult] = field(default_factory=list)

    @property
    def total_elapsed_ms(self) -> float:
        """Total elapsed runtime across all executed stages."""
        return sum(r.elapsed_ms for r in self.stage_results)

    @property
    def all_succeeded(self) -> bool:
        """True if every executed stage completed without error."""
        return all(r.succeeded for r in self.stage_results)


@runtime_checkable
class PipelineStage(Protocol):
    """Protocol implemented by all composable NLP pipeline stages."""

    @property
    def name(self) -> str:
        """Unique human-readable stage name."""
        ...

    def process(self, doc: DocumentView, context: NLPContext) -> DocumentView:
        """Transform or enrich ``doc`` in place and return it."""
        ...


class NLPPipeline:
    """Executes an ordered sequence of :class:`PipelineStage` processors."""

    def __init__(
        self,
        stages: Sequence[PipelineStage] = (),
        *,
        pipeline_name: str = "default",
    ) -> None:
        self._pipeline_name = pipeline_name
        self._stages: list[PipelineStage] = list(stages)

    @property
    def name(self) -> str:
        """Return the configured pipeline identifier."""
        return self._pipeline_name

    @property
    def stages(self) -> tuple[PipelineStage, ...]:
        """Return the registered stages in execution order."""
        return tuple(self._stages)

    def add_stage(self, stage: PipelineStage) -> NLPPipeline:
        """Append a stage to the pipeline and return ``self`` for chaining."""
        self._stages.append(stage)
        return self

    def run(
        self,
        doc: DocumentView,
        context: NLPContext | None = None,
    ) -> tuple[DocumentView, PipelineMetrics]:
        """Run all stages over ``doc`` and return the enriched document and metrics."""
        ctx = context or NLPContext()
        metrics = PipelineMetrics()
        current = doc
        for stage in self._stages:
            started = time.perf_counter()
            try:
                current = stage.process(current, ctx)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                metrics.stage_results.append(
                    StageResult(stage_name=stage.name, elapsed_ms=elapsed_ms, succeeded=True)
                )
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                metrics.stage_results.append(
                    StageResult(
                        stage_name=stage.name,
                        elapsed_ms=elapsed_ms,
                        succeeded=False,
                        error=str(exc),
                    )
                )
                logger.exception("NLP stage '%s' failed on doc '%s'", stage.name, current.doc_id)
                if ctx.fail_fast:
                    raise StageError(stage.name, str(exc), cause=exc) from exc
        return current, metrics


def validate_span_bounds(span: TextSpan, text_length: int) -> None:
    """Validate that ``span`` lies within ``[0, text_length]``."""
    if text_length < 0:
        raise ValueError("text_length must be non-negative")
    if span.end > text_length:
        raise ValueError(
            f"Span [{span.start}, {span.end}) exceeds document length {text_length}"
        )


def merge_overlapping_spans(
    spans: Iterable[TextSpan],
    *,
    source_text: str | None = None,
    merge_adjacent: bool = False,
) -> list[TextSpan]:
    """Merge overlapping (and optionally adjacent) spans in ascending order."""
    ordered = sorted(spans, key=lambda s: (s.start, s.end))
    if not ordered:
        return []
    merged: list[TextSpan] = [ordered[0]]
    for candidate in ordered[1:]:
        last = merged[-1]
        should_merge = candidate.start <= last.end if merge_adjacent else candidate.start < last.end
        if should_merge:
            new_end = max(last.end, candidate.end)
            new_text = (
                source_text[last.start : new_end]
                if source_text is not None
                else (last.text if new_end == last.end else "")
            )
            merged[-1] = TextSpan(start=last.start, end=new_end, text=new_text)
        else:
            merged.append(candidate)
    return merged
