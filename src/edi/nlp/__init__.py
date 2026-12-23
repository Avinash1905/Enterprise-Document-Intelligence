"""Enterprise Document Intelligence NLP package.

Provides composable pipeline interfaces, document annotation schemas,
and concrete processors for chunking, NER, classification, PII redaction,
summarization, embeddings, language utilities, topic extraction, and
risk/contradiction analysis.
"""

from edi.nlp.base import (
    Annotation,
    ClassificationLabel,
    DocumentView,
    Entity,
    NLPContext,
    NLPError,
    NLPPipeline,
    PipelineMetrics,
    PipelineStage,
    StageError,
    StageResult,
    TextSpan,
    merge_overlapping_spans,
    validate_span_bounds,
)

__all__ = [
    "Annotation",
    "ClassificationLabel",
    "DocumentView",
    "Entity",
    "NLPContext",
    "NLPError",
    "NLPPipeline",
    "PipelineMetrics",
    "PipelineStage",
    "StageError",
    "StageResult",
    "TextSpan",
    "merge_overlapping_spans",
    "validate_span_bounds",
]
