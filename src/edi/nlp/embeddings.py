"""Embedding provider adapters, LRU caching, and batched vectorization."""

from __future__ import annotations

import hashlib
import math
import re
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """Return an L2-normalized copy of ``vector`` (zeros preserved)."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return [0.0 for _ in vector]
    return [v / norm for v in vector]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between equal-length vectors."""
    if len(a) != len(b):
        raise ValueError(f"Vector dimension mismatch: {len(a)} != {len(b)}")
    if not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass(frozen=True, slots=True)
class EmbeddingBatchResult:
    """Vectors paired with telemetry produced by :class:`BatchVectorizer`."""

    vectors: list[list[float]]
    model_name: str
    dimension: int
    total_texts: int
    cache_hits: int = 0
    elapsed_ms: float = 0.0
    metadata: dict[str, int] = field(default_factory=dict)


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Protocol implemented by dense text embedding backends."""

    @property
    def model_name(self) -> str:
        """Identifier of the embedding model."""
        ...

    @property
    def dimension(self) -> int:
        """Dimensionality of output vectors."""
        ...

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Compute embeddings for a batch of texts in matching order."""
        ...


class HashingEmbeddingProvider:
    """Deterministic local embedding backend using signed feature hashing.

    Useful for unit tests, offline pipelines, and low-latency lexical baselines
    without requiring external GPU models or network calls.
    """

    def __init__(
        self,
        dimension: int = 256,
        *,
        include_char_ngrams: bool = True,
        model_name: str = "edi-hash-embed-v1",
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self._dimension = dimension
        self._include_char_ngrams = include_char_ngrams
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def _hash_feature(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        raw_int = int.from_bytes(digest, byteorder="big", signed=False)
        bucket = raw_int % self._dimension
        sign = 1.0 if ((raw_int >> 63) & 1) == 0 else -1.0
        return bucket, sign

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dimension
        tokens = [tok.lower() for tok in _TOKEN_RE.findall(text)]
        for tok in tokens:
            idx, sign = self._hash_feature(f"w:{tok}")
            vec[idx] += sign * 1.5
            if self._include_char_ngrams and len(tok) >= 3:
                for i in range(len(tok) - 2):
                    g_idx, g_sign = self._hash_feature(f"c3:{tok[i:i+3]}")
                    vec[g_idx] += g_sign * 0.4
        for i in range(len(tokens) - 1):
            b_idx, b_sign = self._hash_feature(f"b:{tokens[i]}_{tokens[i+1]}")
            vec[b_idx] += b_sign * 0.8
        return l2_normalize(vec)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


class SentenceTransformerAdapter:
    """Adapter around optional ``sentence-transformers`` models."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", *, normalize: bool = True) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed; install edi[embeddings] or use "
                "HashingEmbeddingProvider for offline execution."
            ) from exc
        self._model = SentenceTransformer(model_name)
        self._model_name = model_name
        self._normalize = normalize
        dim = self._model.get_sentence_embedding_dimension()
        self._dimension = int(dim) if dim is not None else 0

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        raw = self._model.encode(list(texts), normalize_embeddings=self._normalize)
        return [[float(x) for x in row] for row in raw]


class CachingEmbeddingProvider:
    """Content-addressed LRU cache wrapper around any :class:`EmbeddingProvider`."""

    def __init__(self, inner: EmbeddingProvider, *, max_entries: int = 10_000) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self._inner = inner
        self._max_entries = max_entries
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @property
    def model_name(self) -> str:
        return self._inner.model_name

    @property
    def dimension(self) -> int:
        return self._inner.dimension

    def _cache_key(self, text: str) -> str:
        payload = f"{self.model_name}:{text}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        results: list[list[float] | None] = [None] * len(texts)
        missing_texts: list[str] = []
        missing_indices: list[int] = []
        missing_keys: list[str] = []

        for idx, text in enumerate(texts):
            key = self._cache_key(text)
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                results[idx] = list(cached)
                self.hits += 1
            else:
                self.misses += 1
                missing_texts.append(text)
                missing_indices.append(idx)
                missing_keys.append(key)

        if missing_texts:
            computed = self._inner.embed_texts(missing_texts)
            if len(computed) != len(missing_texts):
                raise RuntimeError("EmbeddingProvider returned mismatched vector count")
            for idx, key, vec in zip(missing_indices, missing_keys, computed):
                copy_vec = list(vec)
                results[idx] = copy_vec
                self._cache[key] = copy_vec
                self._cache.move_to_end(key)
                while len(self._cache) > self._max_entries:
                    self._cache.popitem(last=False)

        return [vec if vec is not None else [0.0] * self.dimension for vec in results]

    def clear_cache(self) -> None:
        self._cache.clear()
        self.hits = 0
        self.misses = 0


class BatchVectorizer:
    """Chunks large corpora into provider batches with exponential backoff retries."""

    def __init__(
        self,
        provider: EmbeddingProvider,
        *,
        batch_size: int = 64,
        max_retries: int = 2,
        retry_delay_s: float = 0.05,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        self._provider = provider
        self._batch_size = batch_size
        self._max_retries = max_retries
        self._retry_delay_s = retry_delay_s

    def _call_with_retry(self, batch: Sequence[str]) -> list[list[float]]:
        attempt = 0
        while True:
            try:
                return self._provider.embed_texts(batch)
            except Exception:
                if attempt >= self._max_retries:
                    raise
                time.sleep(self._retry_delay_s * (2 ** attempt))
                attempt += 1

    def vectorize(self, texts: Sequence[str]) -> EmbeddingBatchResult:
        started = time.perf_counter()
        if not texts:
            return EmbeddingBatchResult(
                vectors=[],
                model_name=self._provider.model_name,
                dimension=self._provider.dimension,
                total_texts=0,
                elapsed_ms=0.0,
            )
        hits_before = self._provider.hits if isinstance(self._provider, CachingEmbeddingProvider) else 0
        all_vectors: list[list[float]] = []
        batch_count = 0
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            all_vectors.extend(self._call_with_retry(batch))
            batch_count += 1
        hits_after = self._provider.hits if isinstance(self._provider, CachingEmbeddingProvider) else 0
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return EmbeddingBatchResult(
            vectors=all_vectors,
            model_name=self._provider.model_name,
            dimension=self._provider.dimension,
            total_texts=len(texts),
            cache_hits=hits_after - hits_before,
            elapsed_ms=elapsed_ms,
            metadata={"batch_count": batch_count},
        )
