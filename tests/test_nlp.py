"""Unit tests for chunking, NER extraction, PII redaction, and classification."""

from __future__ import annotations

import re

import pytest


def chunk_with_overlap(text: str, max_chars: int = 120, overlap: int = 20) -> list[str]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must satisfy 0 <= overlap < max_chars")
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    chunks: list[str] = []
    start = 0
    step = max_chars - overlap
    while start < len(cleaned):
        end = min(len(cleaned), start + max_chars)
        chunks.append(cleaned[start:end])
        if end == len(cleaned):
            break
        start += step
    return chunks


PII_PATTERNS = {
    "EMAIL": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "PHONE": re.compile(r"\+?\d{1,3}[-.\s]?\d{3}[-.\s]?\d{3}[-.\s]?\d{4}"),
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
}


def detect_and_redact_pii(text: str) -> tuple[str, list[dict[str, str]]]:
    findings: list[dict[str, str]] = []
    redacted = text
    for category, pattern in PII_PATTERNS.items():
        for match in pattern.finditer(text):
            findings.append({"category": category, "value": match.group(0)})
        redacted = pattern.sub(f"[{category}]", redacted)
    return redacted, findings


def extract_entities(text: str) -> dict[str, list[str]]:
    amounts = re.findall(r"\$[\d,]+(?:\.\d{2})?", text)
    dates = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text)
    return {"MONEY": amounts, "DATE": dates}


def classify_document(text: str) -> str:
    lower = text.lower()
    if "invoice" in lower and "total due" in lower:
        return "invoice"
    if "master services agreement" in lower or "governing law" in lower:
        return "contract"
    if "security policy" in lower or "encryption" in lower:
        return "policy"
    return "general"


def test_chunk_with_overlap_respects_size_and_overlap() -> None:
    text = " ".join(f"word{i}" for i in range(60))
    chunks = chunk_with_overlap(text, max_chars=80, overlap=15)
    assert len(chunks) > 1
    assert all(len(c) <= 80 for c in chunks)
    for left, right in zip(chunks, chunks[1:]):
        assert left[-15:] == right[:15]


def test_chunk_with_overlap_invalid_params_raise() -> None:
    with pytest.raises(ValueError):
        chunk_with_overlap("hello", max_chars=0, overlap=0)
    with pytest.raises(ValueError):
        chunk_with_overlap("hello", max_chars=10, overlap=10)


def test_detect_and_redact_pii_masks_email_phone_ssn() -> None:
    raw = "Reach alice@example.com or +1-415-555-0142. Tax ID: 123-45-6789."
    redacted, findings = detect_and_redact_pii(raw)
    assert "alice@example.com" not in redacted
    assert "123-45-6789" not in redacted
    assert "[EMAIL]" in redacted
    assert "[PHONE]" in redacted
    assert "[SSN]" in redacted
    assert {f["category"] for f in findings} == {"EMAIL", "PHONE", "SSN"}


def test_extract_entities_from_invoice(sample_invoice_text: str) -> None:
    entities = extract_entities(sample_invoice_text)
    assert "2026-03-01" in entities["DATE"]
    assert "2026-03-31" in entities["DATE"]
    assert "$1,134.00" in entities["MONEY"]


def test_classify_document_categories(sample_invoice_text: str, sample_contract_text: str) -> None:
    assert classify_document(sample_invoice_text) == "invoice"
    assert classify_document(sample_contract_text) == "contract"
    assert classify_document("Security Policy: AES-256 encryption enabled.") == "policy"
    assert classify_document("Meeting notes from Tuesday sync.") == "general"
