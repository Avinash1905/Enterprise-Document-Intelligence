"""Deterministic PII detection, Luhn-checked card validation, and masking recipe."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field


_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("PHONE", re.compile(r"\b(?:\+1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}\b")),
    ("CREDIT_CARD", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")),
    ("IPV4", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
)


@dataclass(frozen=True)
class PiiFinding:
    """Single detected PII entity with character offsets and replacement token."""

    entity_type: str
    start: int
    end: int
    token: str
    fingerprint: str


@dataclass
class RedactionResult:
    """Redacted text paired with non-reversible audit findings."""

    redacted_text: str
    findings: list[PiiFinding] = field(default_factory=list)
    counts_by_type: dict[str, int] = field(default_factory=dict)


def _passes_luhn(digits_only: str) -> bool:
    if not digits_only.isdigit() or not (13 <= len(digits_only) <= 19):
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits_only)):
        val = int(ch)
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def _valid_ipv4(raw: str) -> bool:
    parts = raw.split(".")
    if len(parts) != 4:
        return False
    return all(part.isdigit() and 0 <= int(part) <= 255 for part in parts)


def _fingerprint(entity_type: str, raw: str, salt: str) -> str:
    payload = f"{salt}:{entity_type}:{raw}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def _format_replacement(entity_type: str, raw: str, mode: str, salt: str) -> str:
    if mode == "hash":
        return f"<{entity_type}:{_fingerprint(entity_type, raw, salt)}>"
    if mode == "mask":
        if len(raw) <= 4:
            return "*" * len(raw)
        return "*" * (len(raw) - 4) + raw[-4:]
    return f"[REDACTED_{entity_type}]"


def detect_pii(text: str, *, salt: str = "edi-default") -> list[tuple[str, int, int, str]]:
    """Return non-overlapping validated PII spans as (type, start, end, value)."""
    candidates: list[tuple[str, int, int, str]] = []
    for entity_type, pattern in _PII_PATTERNS:
        for match in pattern.finditer(text):
            raw = match.group(0)
            if entity_type == "CREDIT_CARD":
                digits = re.sub(r"\D", "", raw)
                if not _passes_luhn(digits):
                    continue
            elif entity_type == "IPV4" and not _valid_ipv4(raw):
                continue
            candidates.append((entity_type, match.start(), match.end(), raw))

    candidates.sort(key=lambda span: (span[1], -(span[2] - span[1])))
    selected: list[tuple[str, int, int, str]] = []
    cursor = -1
    for item in candidates:
        if item[1] >= cursor:
            selected.append(item)
            cursor = item[2]
    return selected


def redact_text(
    text: str,
    *,
    mode: str = "token",
    salt: str = "edi-default",
    allowed_types: set[str] | None = None,
) -> RedactionResult:
    """Redact PII entities using 'token', 'hash', or 'mask' strategies."""
    if mode not in {"token", "hash", "mask"}:
        raise ValueError(f"unsupported redaction mode: {mode!r}")

    spans = detect_pii(text, salt=salt)
    pieces: list[str] = []
    findings: list[PiiFinding] = []
    counts: dict[str, int] = {}
    pos = 0

    for entity_type, start, end, raw in spans:
        if allowed_types is not None and entity_type not in allowed_types:
            continue
        token = _format_replacement(entity_type, raw, mode, salt)
        pieces.append(text[pos:start])
        pieces.append(token)
        pos = end
        findings.append(
            PiiFinding(
                entity_type=entity_type,
                start=start,
                end=end,
                token=token,
                fingerprint=_fingerprint(entity_type, raw, salt),
            )
        )
        counts[entity_type] = counts.get(entity_type, 0) + 1

    pieces.append(text[pos:])
    return RedactionResult(
        redacted_text="".join(pieces),
        findings=findings,
        counts_by_type=dict(sorted(counts.items())),
    )
