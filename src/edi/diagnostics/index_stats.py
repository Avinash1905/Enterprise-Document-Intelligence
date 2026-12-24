"""Corpus and inverted-index statistics analyzer for search tuning."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field


_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class IndexStatsReport:
    """Distribution metrics describing a tokenized document index."""

    document_count: int
    total_tokens: int
    vocabulary_size: int
    avg_doc_length: float
    min_doc_length: int
    max_doc_length: int
    length_stddev: float
    singleton_term_ratio: float
    type_token_ratio: float
    top_terms: tuple[tuple[str, int], ...]
    tenant_skew_ratio: float = 1.0
    warnings: tuple[str, ...] = field(default_factory=tuple)


def compute_index_stats(
    documents: dict[str, str],
    *,
    top_n: int = 10,
    tenant_map: dict[str, str] | None = None,
) -> IndexStatsReport:
    """Analyze token counts, vocabulary sparsity, length variance, and skew."""
    if not documents:
        return IndexStatsReport(
            document_count=0,
            total_tokens=0,
            vocabulary_size=0,
            avg_doc_length=0.0,
            min_doc_length=0,
            max_doc_length=0,
            length_stddev=0.0,
            singleton_term_ratio=0.0,
            type_token_ratio=0.0,
            top_terms=(),
            tenant_skew_ratio=1.0,
            warnings=("index is empty",),
        )

    term_freq: Counter[str] = Counter()
    lengths: list[int] = []
    tenant_counts: Counter[str] = Counter()

    for doc_id, text in documents.items():
        tokens = _TOKEN_RE.findall(text.lower())
        lengths.append(len(tokens))
        term_freq.update(tokens)
        if tenant_map and doc_id in tenant_map:
            tenant_counts[tenant_map[doc_id]] += 1

    total_tokens = sum(lengths)
    vocab_size = len(term_freq)
    avg_len = total_tokens / len(lengths)
    variance = sum((length - avg_len) ** 2 for length in lengths) / len(lengths)
    stddev = math.sqrt(variance)
    singletons = sum(1 for count in term_freq.values() if count == 1)
    singleton_ratio = singletons / vocab_size if vocab_size else 0.0
    ttr = vocab_size / total_tokens if total_tokens else 0.0

    skew_ratio = 1.0
    if len(tenant_counts) >= 2:
        max_t = max(tenant_counts.values())
        min_t = max(1, min(tenant_counts.values()))
        skew_ratio = round(max_t / min_t, 2)

    warnings: list[str] = []
    if singleton_ratio > 0.7:
        warnings.append("high singleton ratio (>70%) indicates noisy tokenization or OCR typos")
    if avg_len > 0 and stddev / avg_len > 1.5:
        warnings.append("high document length variance; verify chunking bounds")
    if skew_ratio > 10.0:
        warnings.append(f"severe tenant shard skew detected ({skew_ratio}x)")

    return IndexStatsReport(
        document_count=len(documents),
        total_tokens=total_tokens,
        vocabulary_size=vocab_size,
        avg_doc_length=round(avg_len, 2),
        min_doc_length=min(lengths),
        max_doc_length=max(lengths),
        length_stddev=round(stddev, 2),
        singleton_term_ratio=round(singleton_ratio, 4),
        type_token_ratio=round(ttr, 4),
        top_terms=tuple(term_freq.most_common(top_n)),
        tenant_skew_ratio=skew_ratio,
        warnings=tuple(warnings),
    )
