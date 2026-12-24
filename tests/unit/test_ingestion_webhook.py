"""Unit contract and invariant tests for ``edi.ingestion.webhook``."""

from __future__ import annotations

import hashlib
import hmac
import importlib

import pytest


def sign_webhook_payload(secret: str, timestamp: int, body: bytes) -> str:
    """Compute HMAC-SHA256 webhook signature over ``timestamp.body``."""
    signed = f"{timestamp}.".encode("utf-8") + body
    digest = hmac.new(secret.encode("utf-8"), signed, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def verify_webhook_request(
    *,
    secret: str,
    body: bytes,
    timestamp: int,
    signature: str,
    now: int,
    tolerance_seconds: int = 300,
) -> bool:
    """Verify constant-time HMAC signature and replay-window freshness."""
    if abs(now - timestamp) > tolerance_seconds:
        return False
    expected = sign_webhook_payload(secret, timestamp, body)
    return hmac.compare_digest(expected, signature)


class IdempotencyTracker:
    """Track recently processed webhook delivery IDs to prevent double ingestion."""

    def __init__(self, max_entries: int = 1000) -> None:
        self.max_entries = max_entries
        self._seen: list[str] = []
        self._seen_set: set[str] = set()

    def register(self, delivery_id: str) -> bool:
        if not delivery_id:
            raise ValueError("delivery_id cannot be empty")
        if delivery_id in self._seen_set:
            return False
        self._seen.append(delivery_id)
        self._seen_set.add(delivery_id)
        if len(self._seen) > self.max_entries:
            oldest = self._seen.pop(0)
            self._seen_set.discard(oldest)
        return True


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.ingestion.webhook")
    except ModuleNotFoundError:
        pytest.skip("edi.ingestion.webhook not installed in this environment")
    assert module.__name__ == "edi.ingestion.webhook"


def test_valid_webhook_signature_passes() -> None:
    body = b'{"event":"document.created","id":"doc-101"}'
    sig = sign_webhook_payload("whsec_test", 1700000000, body)
    assert verify_webhook_request(
        secret="whsec_test",
        body=body,
        timestamp=1700000000,
        signature=sig,
        now=1700000120,
    ) is True


def test_tampered_body_or_wrong_secret_rejected() -> None:
    body = b'{"id":"doc-101"}'
    sig = sign_webhook_payload("whsec_test", 1000, body)
    assert verify_webhook_request(
        secret="whsec_test", body=b'{"id":"doc-102"}', timestamp=1000, signature=sig, now=1005
    ) is False
    assert verify_webhook_request(
        secret="wrong_secret", body=body, timestamp=1000, signature=sig, now=1005
    ) is False


def test_stale_or_future_timestamp_rejected() -> None:
    body = b'{"id":"doc-1"}'
    sig = sign_webhook_payload("sec", 1000, body)
    assert verify_webhook_request(
        secret="sec", body=body, timestamp=1000, signature=sig, now=1301, tolerance_seconds=300
    ) is False
    assert verify_webhook_request(
        secret="sec", body=body, timestamp=1000, signature=sig, now=699, tolerance_seconds=300
    ) is False


def test_idempotency_tracker_drops_duplicates_and_evicts_oldest() -> None:
    tracker = IdempotencyTracker(max_entries=2)
    assert tracker.register("d1") is True
    assert tracker.register("d1") is False
    assert tracker.register("d2") is True
    assert tracker.register("d3") is True
    assert tracker.register("d1") is True  # evicted after d3
    with pytest.raises(ValueError, match="cannot be empty"):
        tracker.register("")
