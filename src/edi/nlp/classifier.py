"""Document classification and hierarchical taxonomy routing."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from edi.nlp.base import ClassificationLabel, DocumentView, NLPContext

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{1,}")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "been", "have", "has", "had", "not", "but", "all", "can", "will", "would",
        "shall", "may", "such", "any", "into", "than", "then", "its", "our", "your",
    }
)


def tokenize_for_classification(text: str) -> list[str]:
    """Lowercase and filter stop tokens for bag-of-words classification."""
    return [tok.lower() for tok in _TOKEN_RE.findall(text) if tok.lower() not in _STOPWORDS]


@dataclass(frozen=True, slots=True)
class TaxonomyNode:
    """Single node inside a hierarchical document taxonomy."""

    label: str
    path: tuple[str, ...]
    route_queue: str
    keywords: tuple[str, ...] = ()
    threshold: float = 0.45


class DocumentTaxonomy:
    """Hierarchical taxonomy mapping document classes to routing queues."""

    def __init__(self, nodes: Iterable[TaxonomyNode] = ()) -> None:
        self._nodes: dict[str, TaxonomyNode] = {}
        for node in nodes:
            self.register(node)

    def register(self, node: TaxonomyNode) -> None:
        """Add or replace a taxonomy node."""
        self._nodes[node.label] = node

    def get(self, label: str) -> TaxonomyNode | None:
        """Look up a taxonomy node by label name."""
        return self._nodes.get(label)

    def path_for(self, label: str) -> tuple[str, ...]:
        """Return the full ancestor path tuple for ``label``."""
        node = self._nodes.get(label)
        return node.path if node is not None else (label,)

    def queue_for(self, label: str, fallback: str = "manual_review") -> str:
        """Return the routing queue for ``label`` or ``fallback``."""
        node = self._nodes.get(label)
        return node.route_queue if node is not None else fallback

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(self._nodes.keys())

    @classmethod
    def default_enterprise(cls) -> DocumentTaxonomy:
        """Create a ready-to-use taxonomy for common enterprise documents."""
        return cls(
            [
                TaxonomyNode(
                    label="contract",
                    path=("legal", "contract"),
                    route_queue="legal_ops",
                    keywords=("agreement", "indemnification", "termination", "whereas", "liability"),
                    threshold=0.45,
                ),
                TaxonomyNode(
                    label="invoice",
                    path=("finance", "invoice"),
                    route_queue="accounts_payable",
                    keywords=("invoice", "subtotal", "amount due", "remit", "purchase order", "net 30"),
                    threshold=0.45,
                ),
                TaxonomyNode(
                    label="policy",
                    path=("compliance", "policy"),
                    route_queue="compliance_review",
                    keywords=("policy", "compliance", "control", "mandatory", "audit", "governance"),
                    threshold=0.45,
                ),
                TaxonomyNode(
                    label="incident_report",
                    path=("security", "incident_report"),
                    route_queue="secops",
                    keywords=("incident", "breach", "severity", "remediation", "outage", "root cause"),
                    threshold=0.45,
                ),
                TaxonomyNode(
                    label="resume",
                    path=("hr", "resume"),
                    route_queue="talent_acquisition",
                    keywords=("experience", "education", "skills", "university", "bachelor", "references"),
                    threshold=0.50,
                ),
            ]
        )


@runtime_checkable
class DocumentClassifier(Protocol):
    """Protocol for document classifiers producing ranked labels."""

    def predict(self, text: str, *, top_k: int = 3) -> list[ClassificationLabel]:
        """Return up to ``top_k`` ranked classification labels for ``text``."""
        ...


class KeywordRuleClassifier:
    """Deterministic weighted keyword classifier backed by a taxonomy."""

    def __init__(self, taxonomy: DocumentTaxonomy) -> None:
        self._taxonomy = taxonomy

    def predict(self, text: str, *, top_k: int = 3) -> list[ClassificationLabel]:
        lowered = text.lower()
        scores: list[tuple[str, float, list[str]]] = []
        for label in self._taxonomy.labels:
            node = self._taxonomy.get(label)
            if node is None or not node.keywords:
                continue
            matched = [kw for kw in node.keywords if kw.lower() in lowered]
            if not matched:
                continue
            confidence = min(0.99, len(matched) / max(len(node.keywords) * 0.75, 1.0))
            scores.append((label, confidence, matched))
        scores.sort(key=lambda item: (-item[1], item[0]))
        return [
            ClassificationLabel(
                name=label,
                confidence=round(conf, 4),
                taxonomy_path=self._taxonomy.path_for(label),
                metadata={"matched_keywords": matched, "classifier": "keyword_rule"},
            )
            for label, conf, matched in scores[:top_k]
        ]


class MultinomialNaiveBayesClassifier:
    """Pure-Python multinomial Naive Bayes classifier with Laplace smoothing."""

    def __init__(
        self,
        *,
        alpha: float = 1.0,
        taxonomy: DocumentTaxonomy | None = None,
    ) -> None:
        if alpha <= 0.0:
            raise ValueError("Laplace smoothing alpha must be positive")
        self.alpha = alpha
        self._taxonomy = taxonomy or DocumentTaxonomy()
        self._class_doc_counts: Counter[str] = Counter()
        self._class_token_counts: dict[str, Counter[str]] = {}
        self._class_total_tokens: Counter[str] = Counter()
        self._vocab: set[str] = set()
        self._total_docs = 0

    def fit(self, samples: Sequence[tuple[str, str]]) -> MultinomialNaiveBayesClassifier:
        """Fit the model from ``(text, label)`` pairs."""
        if not samples:
            raise ValueError("Training samples must be non-empty")
        for text, label in samples:
            tokens = tokenize_for_classification(text)
            self._class_doc_counts[label] += 1
            self._total_docs += 1
            counter = self._class_token_counts.setdefault(label, Counter())
            counter.update(tokens)
            self._class_total_tokens[label] += len(tokens)
            self._vocab.update(tokens)
        return self

    def predict_proba(self, text: str) -> dict[str, float]:
        """Compute normalized posterior probabilities for each trained class."""
        if self._total_docs == 0:
            raise RuntimeError("Classifier must be fitted before calling predict_proba")
        tokens = tokenize_for_classification(text)
        vocab_size = max(len(self._vocab), 1)
        log_scores: dict[str, float] = {}
        for label, doc_count in self._class_doc_counts.items():
            log_prob = math.log(doc_count / self._total_docs)
            denom = self._class_total_tokens[label] + self.alpha * vocab_size
            counts = self._class_token_counts[label]
            for tok in tokens:
                log_prob += math.log((counts.get(tok, 0) + self.alpha) / denom)
            log_scores[label] = log_prob
        max_log = max(log_scores.values())
        exp_scores = {lbl: math.exp(score - max_log) for lbl, score in log_scores.items()}
        norm = sum(exp_scores.values())
        return {lbl: val / norm for lbl, val in exp_scores.items()}

    def predict(self, text: str, *, top_k: int = 3) -> list[ClassificationLabel]:
        probs = self.predict_proba(text)
        ranked = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return [
            ClassificationLabel(
                name=label,
                confidence=round(min(1.0, max(0.0, prob)), 4),
                taxonomy_path=self._taxonomy.path_for(label),
                metadata={"classifier": "multinomial_nb"},
            )
            for label, prob in ranked
        ]


@dataclass(frozen=True, slots=True)
class RoutingDecision:
    """Result of routing a classified document to a downstream queue."""

    primary_label: str | None
    queue: str
    confidence: float
    accepted: bool
    secondary_labels: tuple[str, ...] = ()
    reason: str = ""
    metadata: dict[str, str] = field(default_factory=dict)


class TaxonomyRouter:
    """Routes documents based on classifier predictions and taxonomy thresholds."""

    def __init__(
        self,
        classifier: DocumentClassifier,
        taxonomy: DocumentTaxonomy,
        *,
        default_threshold: float = 0.45,
        fallback_queue: str = "manual_review",
        secondary_threshold: float = 0.25,
    ) -> None:
        self._classifier = classifier
        self._taxonomy = taxonomy
        self._default_threshold = default_threshold
        self._fallback_queue = fallback_queue
        self._secondary_threshold = secondary_threshold

    def route(self, text: str, *, top_k: int = 5) -> tuple[list[ClassificationLabel], RoutingDecision]:
        labels = self._classifier.predict(text, top_k=top_k)
        if not labels:
            return [], RoutingDecision(
                primary_label=None,
                queue=self._fallback_queue,
                confidence=0.0,
                accepted=False,
                reason="no_predictions",
            )
        top = labels[0]
        node = self._taxonomy.get(top.name)
        threshold = node.threshold if node is not None else self._default_threshold
        secondaries = tuple(
            lbl.name for lbl in labels[1:] if lbl.confidence >= self._secondary_threshold
        )
        if top.confidence >= threshold:
            return labels, RoutingDecision(
                primary_label=top.name,
                queue=self._taxonomy.queue_for(top.name, fallback=self._fallback_queue),
                confidence=top.confidence,
                accepted=True,
                secondary_labels=secondaries,
                reason="above_threshold",
            )
        return labels, RoutingDecision(
            primary_label=top.name,
            queue=self._fallback_queue,
            confidence=top.confidence,
            accepted=False,
            secondary_labels=secondaries,
            reason=f"below_threshold:{threshold:.2f}",
        )


class ClassificationStage:
    """NLP pipeline stage running a :class:`TaxonomyRouter`."""

    def __init__(self, router: TaxonomyRouter, *, stage_name: str = "classifier") -> None:
        self._router = router
        self._stage_name = stage_name

    @property
    def name(self) -> str:
        return self._stage_name

    def process(self, doc: DocumentView, context: NLPContext) -> DocumentView:
        labels, decision = self._router.route(doc.text)
        doc.labels.extend(labels)
        doc.metadata["route_queue"] = decision.queue
        doc.metadata["route_accepted"] = decision.accepted
        doc.metadata["route_reason"] = decision.reason
        return doc
