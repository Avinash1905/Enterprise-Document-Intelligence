"""Validator for chunk sizing, character offsets, ordering, and deduplication."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from edi.validators import ValidationReport


@dataclass(frozen=True)
class ChunkRecord:
    """Chunk artifact checked prior to embedding or indexing."""

    chunk_id: str
    doc_id: str
    index: int
    start_char: int
    end_char: int
    text: str


@dataclass(frozen=True)
class ChunkPolicy:
    """Bounds governing acceptable chunk sizes and offsets."""

    min_chars: int = 20
    max_chars: int = 4000
    allow_duplicates: bool = False
    require_contiguous_indices: bool = True


def _text_hash(text: str) -> str:
    normalized = " ".join(text.split()).lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def validate_chunks(
    chunks: list[ChunkRecord],
    *,
    source_length: int | None = None,
    policy: ChunkPolicy | None = None,
) -> ValidationReport:
    """Validate chunk collection integrity against a ChunkPolicy."""
    cfg = policy or ChunkPolicy()
    report = ValidationReport(validator="chunk_validator")
    if not chunks:
        report.add("CHUNK_EMPTY_SET", "chunk list must not be empty")
        return report

    seen_ids: set[str] = set()
    seen_hashes: dict[str, str] = {}
    doc_ids = {c.doc_id for c in chunks}
    if len(doc_ids) > 1:
        report.add(
            "CHUNK_MIXED_DOC_IDS",
            f"chunks span multiple documents: {sorted(doc_ids)}",
            severity="warning",
        )

    ordered = sorted(chunks, key=lambda c: c.index)
    for expected_idx, chunk in enumerate(ordered):
        path = f"$.chunks[{chunk.chunk_id}]"
        if chunk.chunk_id in seen_ids:
            report.add("CHUNK_DUPLICATE_ID", f"duplicate chunk_id '{chunk.chunk_id}'", path=path)
        seen_ids.add(chunk.chunk_id)

        if cfg.require_contiguous_indices and chunk.index != expected_idx:
            report.add(
                "CHUNK_INDEX_GAP",
                f"expected sequential index {expected_idx}, got {chunk.index}",
                path=path,
                severity="warning",
            )

        if chunk.start_char < 0 or chunk.end_char <= chunk.start_char:
            report.add(
                "CHUNK_BAD_SPAN",
                f"invalid character span [{chunk.start_char}, {chunk.end_char})",
                path=path,
            )
        if source_length is not None and chunk.end_char > source_length:
            report.add(
                "CHUNK_SPAN_OVERFLOW",
                f"end_char {chunk.end_char} exceeds source_length {source_length}",
                path=path,
            )

        stripped = chunk.text.strip()
        if not stripped:
            report.add("CHUNK_BLANK_TEXT", "chunk text must not be blank", path=path)
            continue

        if len(stripped) < cfg.min_chars:
            report.add(
                "CHUNK_TOO_SHORT",
                f"chunk length {len(stripped)} < min_chars {cfg.min_chars}",
                path=path,
                severity="warning",
            )
        if len(chunk.text) > cfg.max_chars:
            report.add(
                "CHUNK_TOO_LONG",
                f"chunk length {len(chunk.text)} > max_chars {cfg.max_chars}",
                path=path,
            )

        digest = _text_hash(stripped)
        if digest in seen_hashes and not cfg.allow_duplicates:
            report.add(
                "CHUNK_DUPLICATE_CONTENT",
                f"chunk duplicates content of '{seen_hashes[digest]}'",
                path=path,
                severity="warning",
            )
        seen_hashes.setdefault(digest, chunk.chunk_id)

    return report
