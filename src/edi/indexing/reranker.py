"""Cross-encoder, lexical interaction, and Maximal Marginal Relevance (MMR) rerankers."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Protocol, runtime_checkable

from edi.indexing.base import SearchHit

_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_STOPWORDS = frozenset(
    {"the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "in", "on", "of", "to", "a", "an"}
)


@runtime_checkable
class Reranker(Protocol):
    """Protocol implemented by second-stage retrieval rerankers."""

    def rerank(
        self,
        query: str,
        hits: Sequence[SearchHit],
        *,
        top_k: int | None = None,
    ) -> list[SearchHit]:
        """Reorder ``hits`` for ``query`` and optionally truncate to ``top_k``."""
        ...


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _WORD_RE.findall(text) if t.lower() not in _STOPWORDS and len(t) > 1]


def _jaccard_tokens(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _dense_cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return 0.0 if (na == 0.0 or nb == 0.0) else dot / (na * nb)


class LexicalCrossReranker:
    """Fast local cross-scoring reranker measuring query-passage interaction."""

    def __init__(
        self,
        *,
        coverage_weight: float = 0.45,
        bigram_weight: float = 0.25,
        exact_phrase_bonus: float = 0.20,
        prior_score_weight: float = 0.10,
    ) -> None:
        self.coverage_weight = coverage_weight
        self.bigram_weight = bigram_weight
        self.exact_phrase_bonus = exact_phrase_bonus
        self.prior_score_weight = prior_score_weight

    def _interaction_score(
        self,
        q_tokens: list[str],
        q_bigrams: set[tuple[str, str]],
        q_phrase: str,
        hit: SearchHit,
        max_prior: float,
    ) -> float:
        d_tokens = _tokens(hit.text)
        if not q_tokens or not d_tokens:
            return (hit.score / max_prior) * self.prior_score_weight if max_prior > 0 else 0.0
        d_set = set(d_tokens)
        q_set = set(q_tokens)
        coverage = len(q_set & d_set) / len(q_set)

        d_bigrams = {(d_tokens[i], d_tokens[i + 1]) for i in range(len(d_tokens) - 1)}
        bigram_score = (len(q_bigrams & d_bigrams) / len(q_bigrams)) if q_bigrams else 0.0

        exact_bonus = 0.0
        if len(q_phrase) >= 4 and q_phrase in hit.text.lower():
            exact_bonus = 1.0
        else:
            # Slight partial bonus for tightly clustered query terms.
            counts = Counter(t for t in d_tokens if t in q_set)
            exact_bonus = min(0.5, sum(min(c, 3) for c in counts.values()) / (len(q_set) * 6.0))

        prior_norm = (hit.score / max_prior) if max_prior > 0 else 0.0
        return (
            self.coverage_weight * coverage
            + self.bigram_weight * bigram_score
            + self.exact_phrase_bonus * exact_bonus
            + self.prior_score_weight * prior_norm
        )

    def rerank(
        self,
        query: str,
        hits: Sequence[SearchHit],
        *,
        top_k: int | None = None,
    ) -> list[SearchHit]:
        if not hits:
            return []
        q_tokens = _tokens(query)
        q_bigrams = {(q_tokens[i], q_tokens[i + 1]) for i in range(len(q_tokens) - 1)}
        q_phrase = re.sub(r"\s+", " ", query.strip().lower())
        max_prior = max((h.score for h in hits), default=0.0)

        scored: list[SearchHit] = []
        for hit in hits:
            new_score = self._interaction_score(q_tokens, q_bigrams, q_phrase, hit, max_prior)
            scored.append(
                SearchHit(
                    record_id=hit.record_id,
                    score=round(new_score, 6),
                    text=hit.text,
                    doc_id=hit.doc_id,
                    metadata=dict(hit.metadata),
                    score_components={**hit.score_components, "cross_lexical": round(new_score, 6)},
                    source="rerank_cross_lexical",
                )
            )
        scored.sort(key=lambda h: (-h.score, h.record_id))
        return scored[:top_k] if top_k is not None else scored


class CrossEncoderAdapter:
    """Adapter around optional ``sentence_transformers.CrossEncoder`` models."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        try:
            from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required for CrossEncoderAdapter; "
                "use LexicalCrossReranker when running without optional ML dependencies."
            ) from exc
        self._model = CrossEncoder(model_name)
        self._model_name = model_name

    def rerank(
        self,
        query: str,
        hits: Sequence[SearchHit],
        *,
        top_k: int | None = None,
    ) -> list[SearchHit]:
        if not hits:
            return []
        pairs = [(query, hit.text) for hit in hits]
        scores = self._model.predict(pairs)
        reranked = [
            SearchHit(
                record_id=hit.record_id,
                score=round(float(score), 6),
                text=hit.text,
                doc_id=hit.doc_id,
                metadata=dict(hit.metadata),
                score_components={**hit.score_components, "cross_encoder": round(float(score), 6)},
                source=f"rerank:{self._model_name}",
            )
            for hit, score in zip(hits, scores)
        ]
        reranked.sort(key=lambda h: (-h.score, h.record_id))
        return reranked[:top_k] if top_k is not None else reranked


class MMRReranker:
    """Maximal Marginal Relevance reranker balancing relevance and result diversity."""

    def __init__(
        self,
        *,
        lambda_param: float = 0.7,
        embedding_lookup: Callable[[str], Sequence[float] | None] | None = None,
    ) -> None:
        if not (0.0 <= lambda_param <= 1.0):
            raise ValueError("lambda_param must be within [0, 1]")
        self.lambda_param = lambda_param
        self._embedding_lookup = embedding_lookup

    def _similarity(
        self,
        a: SearchHit,
        b: SearchHit,
        token_cache: dict[str, set[str]],
        vec_cache: dict[str, Sequence[float] | None],
    ) -> float:
        if self._embedding_lookup is not None:
            va = vec_cache.get(a.record_id)
            vb = vec_cache.get(b.record_id)
            if va is not None and vb is not None:
                return max(0.0, _dense_cosine(va, vb))
        return _jaccard_tokens(token_cache[a.record_id], token_cache[b.record_id])

    def rerank(
        self,
        query: str,
        hits: Sequence[SearchHit],
        *,
        top_k: int | None = None,
    ) -> list[SearchHit]:
        if not hits:
            return []
        limit = len(hits) if top_k is None else min(top_k, len(hits))
        scores = [h.score for h in hits]
        low, high = min(scores), max(scores)
        span = (high - low) or 1.0
        rel_scores = {h.record_id: (h.score - low) / span if high != low else 1.0 for h in hits}

        token_cache = {h.record_id: set(_tokens(h.text)) for h in hits}
        vec_cache: dict[str, Sequence[float] | None] = {}
        if self._embedding_lookup is not None:
            for h in hits:
                vec_cache[h.record_id] = self._embedding_lookup(h.record_id)

        candidates = list(hits)
        selected: list[SearchHit] = []
        while candidates and len(selected) < limit:
            best_idx = 0
            best_mmr = -float("inf")
            for idx, cand in enumerate(candidates):
                max_sim = (
                    max(self._similarity(cand, prev, token_cache, vec_cache) for prev in selected)
                    if selected
                    else 0.0
                )
                mmr_score = (
                    self.lambda_param * rel_scores[cand.record_id]
                    - (1.0 - self.lambda_param) * max_sim
                )
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = idx
            chosen = candidates.pop(best_idx)
            selected.append(
                SearchHit(
                    record_id=chosen.record_id,
                    score=round(best_mmr, 6),
                    text=chosen.text,
                    doc_id=chosen.doc_id,
                    metadata=dict(chosen.metadata),
                    score_components={**chosen.score_components, "mmr": round(best_mmr, 6)},
                    source="rerank_mmr",
                )
            )
        return selected


class RerankPipeline:
    """Chains multiple rerankers sequentially (e.g. CrossEncoder -> MMR)."""

    def __init__(self, rerankers: Sequence[Reranker]) -> None:
        self._rerankers = list(rerankers)

    def rerank(
        self,
        query: str,
        hits: Sequence[SearchHit],
        *,
        top_k: int | None = None,
    ) -> list[SearchHit]:
        current = list(hits)
        for idx, reranker in enumerate(self._rerankers):
            is_last = idx == len(self._rerankers) - 1
            current = reranker.rerank(query, current, top_k=top_k if is_last else None)
        return current
