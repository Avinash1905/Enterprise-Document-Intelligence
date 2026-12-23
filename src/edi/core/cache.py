"""In-memory LRU/TTL cache and cryptographic content-hashing helpers."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
import functools
import hashlib
import json
from pathlib import Path
import threading
import time
from typing import Any, BinaryIO, Generic, ParamSpec, TypeVar

__all__ = [
    "CacheEntry",
    "CacheStats",
    "HashAlgorithm",
    "LRUTTLCache",
    "NamespacedCache",
    "compute_bytes_hash",
    "compute_canonical_key",
    "compute_file_hash",
    "compute_stream_hash",
    "memoize_ttl",
]

K = TypeVar("K")
V = TypeVar("V")
P = ParamSpec("P")
R = TypeVar("R")

_CHUNK_SIZE = 64 * 1024


class HashAlgorithm(StrEnum):
    """Supported digest algorithms for content addressing and deduplication."""

    SHA256 = "sha256"
    SHA512 = "sha512"
    BLAKE2B = "blake2b"
    MD5 = "md5"


def compute_bytes_hash(data: bytes | bytearray | memoryview, algorithm: HashAlgorithm = HashAlgorithm.SHA256) -> str:
    """Compute a hexadecimal digest for an in-memory byte buffer."""
    hasher = hashlib.new(algorithm.value)
    hasher.update(data)
    return hasher.hexdigest()


def compute_stream_hash(
    stream: BinaryIO,
    algorithm: HashAlgorithm = HashAlgorithm.SHA256,
    *,
    chunk_size: int = _CHUNK_SIZE,
) -> tuple[str, int]:
    """Stream-hash a binary file-like object, returning ``(hex_digest, total_bytes)``."""
    hasher = hashlib.new(algorithm.value)
    total = 0
    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            break
        hasher.update(chunk)
        total += len(chunk)
    return hasher.hexdigest(), total


def compute_file_hash(
    path: str | Path,
    algorithm: HashAlgorithm = HashAlgorithm.SHA256,
    *,
    chunk_size: int = _CHUNK_SIZE,
) -> str:
    """Compute the digest of a file on disk without loading it fully into memory."""
    with Path(path).open("rb") as handle:
        digest, _ = compute_stream_hash(handle, algorithm=algorithm, chunk_size=chunk_size)
    return digest


def compute_canonical_key(*parts: Any, algorithm: HashAlgorithm = HashAlgorithm.SHA256) -> str:
    """Build a deterministic cache key hash from arbitrary JSON-serializable parts."""
    encoded = json.dumps(parts, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    return compute_bytes_hash(encoded, algorithm=algorithm)


@dataclass(slots=True)
class CacheEntry(Generic[V]):
    """Internal entry stored inside :class:`LRUTTLCache`."""

    value: V
    created_at: float
    expires_at: float | None
    size_bytes: int = 0
    hits: int = 0

    def is_expired(self, now: float) -> bool:
        return self.expires_at is not None and now >= self.expires_at


@dataclass(frozen=True, slots=True)
class CacheStats:
    """Operational metrics snapshot for a cache instance."""

    hits: int
    misses: int
    evictions: int
    expirations: int
    sets: int
    size: int
    total_bytes: int

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return 0.0 if total == 0 else self.hits / total


class LRUTTLCache(Generic[K, V]):
    """Thread-safe LRU cache with optional per-entry TTL and byte budget."""

    def __init__(
        self,
        *,
        max_size: int = 1024,
        default_ttl_seconds: float | None = 300.0,
        max_bytes: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        sizer: Callable[[V], int] | None = None,
    ) -> None:
        if max_size < 1:
            raise ValueError("LRUTTLCache.max_size must be >= 1")
        if default_ttl_seconds is not None and default_ttl_seconds <= 0:
            raise ValueError("LRUTTLCache.default_ttl_seconds must be > 0 or None")
        if max_bytes is not None and max_bytes < 1:
            raise ValueError("LRUTTLCache.max_bytes must be >= 1 or None")

        self.max_size = max_size
        self.default_ttl_seconds = default_ttl_seconds
        self.max_bytes = max_bytes
        self._clock = clock
        self._sizer = sizer or _default_sizer
        self._lock = threading.RLock()
        self._entries: OrderedDict[K, CacheEntry[V]] = OrderedDict()
        self._total_bytes = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0
        self._sets = 0

    def _remove_entry(self, key: K) -> CacheEntry[V] | None:
        entry = self._entries.pop(key, None)
        if entry is not None:
            self._total_bytes -= entry.size_bytes
        return entry

    def _evict_expired(self, now: float) -> int:
        expired_keys = [k for k, v in self._entries.items() if v.is_expired(now)]
        for key in expired_keys:
            self._remove_entry(key)
            self._expirations += 1
        return len(expired_keys)

    def get(self, key: K, default: V | None = None) -> V | None:
        now = self._clock()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return default
            if entry.is_expired(now):
                self._remove_entry(key)
                self._expirations += 1
                self._misses += 1
                return default
            self._entries.move_to_end(key)
            entry.hits += 1
            self._hits += 1
            return entry.value

    def set(self, key: K, value: V, *, ttl_seconds: float | None = None) -> None:
        now = self._clock()
        ttl = self.default_ttl_seconds if ttl_seconds is None else ttl_seconds
        if ttl is not None and ttl <= 0:
            self.delete(key)
            return
        size_bytes = max(0, int(self._sizer(value))) if self.max_bytes is not None else 0
        if self.max_bytes is not None and size_bytes > self.max_bytes:
            self.delete(key)
            return
        expires_at = None if ttl is None else now + ttl

        with self._lock:
            self._remove_entry(key)
            self._entries[key] = CacheEntry(
                value=value,
                created_at=now,
                expires_at=expires_at,
                size_bytes=size_bytes,
            )
            self._total_bytes += size_bytes
            self._sets += 1
            self._evict_expired(now)
            while len(self._entries) > self.max_size or (
                self.max_bytes is not None and self._total_bytes > self.max_bytes
            ):
                oldest_key = next(iter(self._entries))
                self._remove_entry(oldest_key)
                self._evictions += 1

    def get_or_set(
        self,
        key: K,
        factory: Callable[[], V],
        *,
        ttl_seconds: float | None = None,
    ) -> V:
        sentinel = object()
        existing = self.get(key, default=sentinel)  # type: ignore[arg-type]
        if existing is not sentinel:
            return existing  # type: ignore[return-value]
        value = factory()
        self.set(key, value, ttl_seconds=ttl_seconds)
        return value

    def delete(self, key: K) -> bool:
        with self._lock:
            return self._remove_entry(key) is not None

    def contains(self, key: K) -> bool:
        now = self._clock()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return False
            if entry.is_expired(now):
                self._remove_entry(key)
                self._expirations += 1
                return False
            return True

    def __contains__(self, key: object) -> bool:
        return self.contains(key)  # type: ignore[arg-type]

    def __len__(self) -> int:
        now = self._clock()
        with self._lock:
            self._evict_expired(now)
            return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._total_bytes = 0

    def purge_expired(self) -> int:
        with self._lock:
            return self._evict_expired(self._clock())

    def stats(self) -> CacheStats:
        with self._lock:
            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                expirations=self._expirations,
                sets=self._sets,
                size=len(self._entries),
                total_bytes=self._total_bytes,
            )


def _default_sizer(value: Any) -> int:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return len(value)
    if isinstance(value, str):
        return len(value.encode("utf-8"))
    return 64


class NamespacedCache:
    """View over an :class:`LRUTTLCache` that prefixes keys with a namespace."""

    def __init__(self, cache: LRUTTLCache[str, Any], namespace: str) -> None:
        self._cache = cache
        self._prefix = f"{namespace.strip()}:"

    def _qualify(self, key: str) -> str:
        return f"{self._prefix}{key}"

    def get(self, key: str, default: Any = None) -> Any:
        return self._cache.get(self._qualify(key), default=default)

    def set(self, key: str, value: Any, *, ttl_seconds: float | None = None) -> None:
        self._cache.set(self._qualify(key), value, ttl_seconds=ttl_seconds)

    def delete(self, key: str) -> bool:
        return self._cache.delete(self._qualify(key))


def memoize_ttl(
    *,
    ttl_seconds: float = 60.0,
    max_size: int = 256,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator caching function results in an attached :class:`LRUTTLCache`."""
    cache: LRUTTLCache[str, R] = LRUTTLCache(max_size=max_size, default_ttl_seconds=ttl_seconds)

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            key = compute_canonical_key(func.__qualname__, args, sorted(kwargs.items()))
            return cache.get_or_set(key, lambda: func(*args, **kwargs))

        wrapper.cache = cache  # type: ignore[attr-defined]
        wrapper.cache_clear = cache.clear  # type: ignore[attr-defined]
        return wrapper

    return decorator
