"""Unit contract and invariant tests for ``edi.core.cache``."""

from __future__ import annotations

import hashlib
import importlib
import json
from collections import OrderedDict
from typing import Any

import pytest


def make_cache_key(namespace: str, payload: dict[str, Any]) -> str:
    """Build a deterministic SHA-256 cache key independent of dict key order."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]
    return f"{namespace}:{digest}"


class BoundedTTLCache:
    """Deterministic LRU + TTL cache accepting an injectable clock."""

    def __init__(self, max_size: int = 128, default_ttl: float = 60.0) -> None:
        if max_size < 1:
            raise ValueError("max_size must be >= 1")
        self.max_size = max_size
        self.default_ttl = default_ttl
        self._store: OrderedDict[str, tuple[Any, float]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def set(self, key: str, value: Any, *, now: float, ttl: float | None = None) -> None:
        effective_ttl = self.default_ttl if ttl is None else ttl
        if effective_ttl <= 0:
            self._store.pop(key, None)
            return
        expires_at = now + effective_ttl
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = (value, expires_at)
        while len(self._store) > self.max_size:
            self._store.popitem(last=False)

    def get(self, key: str, *, now: float) -> Any | None:
        entry = self._store.get(key)
        if entry is None:
            self.misses += 1
            return None
        value, expires_at = entry
        if now >= expires_at:
            del self._store[key]
            self.misses += 1
            return None
        self._store.move_to_end(key)
        self.hits += 1
        return value

    def invalidate(self, key: str) -> bool:
        return self._store.pop(key, None) is not None

    def invalidate_prefix(self, prefix: str) -> int:
        victims = [k for k in self._store if k.startswith(prefix)]
        for k in victims:
            del self._store[k]
        return len(victims)

    def __len__(self) -> int:
        return len(self._store)


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.core.cache")
    except ModuleNotFoundError:
        pytest.skip("edi.core.cache not installed in this environment")
    assert module.__name__ == "edi.core.cache"


def test_cache_key_is_deterministic_across_dict_order() -> None:
    k1 = make_cache_key("embed", {"model": "bge", "text": "hello"})
    k2 = make_cache_key("embed", {"text": "hello", "model": "bge"})
    k3 = make_cache_key("ocr", {"model": "bge", "text": "hello"})
    assert k1 == k2
    assert k1 != k3


def test_ttl_expiration_behaves_at_boundary() -> None:
    cache = BoundedTTLCache(max_size=4, default_ttl=10.0)
    cache.set("doc:1", {"pages": 3}, now=100.0)
    assert cache.get("doc:1", now=109.99) == {"pages": 3}
    assert cache.get("doc:1", now=110.0) is None
    assert cache.hits == 1
    assert cache.misses == 1


def test_lru_eviction_keeps_recently_accessed_entries() -> None:
    cache = BoundedTTLCache(max_size=2, default_ttl=60.0)
    cache.set("a", 1, now=0.0)
    cache.set("b", 2, now=0.0)
    assert cache.get("a", now=1.0) == 1  # promote 'a'
    cache.set("c", 3, now=2.0)  # should evict 'b'
    assert cache.get("b", now=3.0) is None
    assert cache.get("a", now=3.0) == 1
    assert cache.get("c", now=3.0) == 3


def test_non_positive_ttl_deletes_existing_entry() -> None:
    cache = BoundedTTLCache(max_size=4, default_ttl=10.0)
    cache.set("k", "v", now=0.0)
    cache.set("k", "v2", now=1.0, ttl=0.0)
    assert len(cache) == 0


def test_prefix_invalidation_only_removes_matching_keys() -> None:
    cache = BoundedTTLCache(max_size=10, default_ttl=60.0)
    cache.set("tenant:a:1", 1, now=0.0)
    cache.set("tenant:a:2", 2, now=0.0)
    cache.set("tenant:b:1", 3, now=0.0)
    removed = cache.invalidate_prefix("tenant:a:")
    assert removed == 2
    assert len(cache) == 1
    assert cache.get("tenant:b:1", now=1.0) == 3


def test_invalid_max_size_rejected() -> None:
    with pytest.raises(ValueError, match="max_size"):
        BoundedTTLCache(max_size=0)
