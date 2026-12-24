"""Reusable end-to-end document intelligence recipes for EDI.

Each recipe is a self-contained, dependency-free pipeline module built on the
Python standard library so callers can run, inspect, and adapt production
patterns without external services.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class RecipeDescriptor:
    """Metadata describing a registered EDI recipe."""

    name: str
    summary: str
    category: str
    module_path: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    tags: tuple[str, ...] = ()


@dataclass
class RecipeRunReport:
    """Standardized result wrapper returned by recipe runners."""

    recipe_name: str
    status: str
    processed_items: int
    payload: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class RecipeRegistry:
    """In-memory catalog of available EDI recipes."""

    def __init__(self) -> None:
        self._entries: dict[str, RecipeDescriptor] = {}
        self._handlers: dict[str, Callable[..., RecipeRunReport]] = {}

    def register(
        self,
        descriptor: RecipeDescriptor,
        handler: Callable[..., RecipeRunReport] | None = None,
    ) -> None:
        if descriptor.name in self._entries:
            raise ValueError(f"recipe '{descriptor.name}' is already registered")
        self._entries[descriptor.name] = descriptor
        if handler is not None:
            self._handlers[descriptor.name] = handler

    def get(self, name: str) -> RecipeDescriptor:
        if name not in self._entries:
            raise KeyError(f"unknown recipe '{name}'")
        return self._entries[name]

    def list_by_category(self, category: str | None = None) -> list[RecipeDescriptor]:
        items = list(self._entries.values())
        if category is not None:
            items = [item for item in items if item.category == category]
        return sorted(items, key=lambda item: item.name)

    def run(self, name: str, *args: Any, **kwargs: Any) -> RecipeRunReport:
        if name not in self._handlers:
            raise KeyError(f"no runnable handler registered for recipe '{name}'")
        return self._handlers[name](*args, **kwargs)


BUILTIN_RECIPES: tuple[RecipeDescriptor, ...] = (
    RecipeDescriptor(
        name="invoice_pipeline",
        summary="Extract headers, line items, taxes, and reconcile totals on invoices.",
        category="extraction",
        module_path="edi.recipes.invoice_pipeline",
        inputs=("raw_text",),
        outputs=("header", "line_items", "reconciliation"),
        tags=("finance", "tables", "reconciliation"),
    ),
    RecipeDescriptor(
        name="contract_review",
        summary="Segment legal contracts, classify clauses, and score risk signals.",
        category="legal",
        module_path="edi.recipes.contract_review",
        inputs=("contract_text",),
        outputs=("clauses", "risk_summary"),
        tags=("legal", "clauses", "risk"),
    ),
    RecipeDescriptor(
        name="compliance_scan",
        summary="Scan document corpora against declarative compliance control rules.",
        category="governance",
        module_path="edi.recipes.compliance_scan",
        inputs=("documents", "rules"),
        outputs=("findings", "scorecard"),
        tags=("gdpr", "soc2", "policy"),
    ),
    RecipeDescriptor(
        name="rag_quickstart",
        summary="Chunk, TF-IDF index, retrieve, and synthesize cited answers.",
        category="retrieval",
        module_path="edi.recipes.rag_quickstart",
        inputs=("corpus", "query"),
        outputs=("hits", "answer"),
        tags=("rag", "search", "citations"),
    ),
    RecipeDescriptor(
        name="batch_ocr",
        summary="Schedule OCR page batches with retries, quality scoring, and checkpoints.",
        category="ingestion",
        module_path="edi.recipes.batch_ocr",
        inputs=("pages",),
        outputs=("results", "metrics"),
        tags=("ocr", "batch"),
    ),
    RecipeDescriptor(
        name="multilingual_ingest",
        summary="Detect script/language, normalize Unicode, and route by locale.",
        category="ingestion",
        module_path="edi.recipes.multilingual_ingest",
        inputs=("documents",),
        outputs=("routed_documents", "language_counts"),
        tags=("i18n", "normalization"),
    ),
    RecipeDescriptor(
        name="table_extraction",
        summary="Parse delimited and aligned ASCII tables into typed records.",
        category="extraction",
        module_path="edi.recipes.table_extraction",
        inputs=("text",),
        outputs=("tables",),
        tags=("tables", "csv"),
    ),
    RecipeDescriptor(
        name="pii_redaction",
        summary="Detect and mask emails, SSNs, cards, and phone numbers with audit map.",
        category="governance",
        module_path="edi.recipes.pii_redaction",
        inputs=("text",),
        outputs=("redacted_text", "findings"),
        tags=("pii", "privacy"),
    ),
    RecipeDescriptor(
        name="eval_runner",
        summary="Run golden retrieval and extraction suites and report regressions.",
        category="evaluation",
        module_path="edi.recipes.eval_runner",
        inputs=("cases", "predictions"),
        outputs=("metrics", "verdict"),
        tags=("eval", "ci"),
    ),
)


def build_default_registry() -> RecipeRegistry:
    """Create a RecipeRegistry populated with metadata for all built-in recipes."""
    registry = RecipeRegistry()
    for descriptor in BUILTIN_RECIPES:
        registry.register(descriptor)
    return registry


__all__ = [
    "BUILTIN_RECIPES",
    "RecipeDescriptor",
    "RecipeRegistry",
    "RecipeRunReport",
    "build_default_registry",
]
