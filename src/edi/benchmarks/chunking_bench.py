"""Benchmarks comparing fixed-window and sentence-aware document chunking."""

from __future__ import annotations

import re
from typing import Any

from edi.benchmarks import run_timed_benchmark


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_VOCAB = (
    "invoice", "contract", "policy", "compliance", "audit", "retention", "tenant",
    "clause", "liability", "payment", "summary", "schedule", "document", "record",
)


def generate_synthetic_documents(doc_count: int = 100, words_per_doc: int = 300) -> list[str]:
    """Generate deterministic prose documents with punctuated sentences."""
    docs: list[str] = []
    vocab_len = len(_VOCAB)
    for d_idx in range(doc_count):
        sentences: list[str] = []
        words_added = 0
        s_idx = 0
        while words_added < words_per_doc:
            length = 12 + ((d_idx + s_idx) % 8)
            words = [_VOCAB[(d_idx * 3 + s_idx * 5 + w) % vocab_len] for w in range(length)]
            words[0] = words[0].capitalize()
            sentences.append(" ".join(words) + ".")
            words_added += length
            s_idx += 1
        docs.append(" ".join(sentences))
    return docs


def fixed_window_chunk(text: str, *, chunk_words: int = 80, overlap_words: int = 16) -> list[str]:
    """Split text into overlapping word windows."""
    words = text.split()
    step = max(1, chunk_words - overlap_words)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + chunk_words]
        if not window:
            break
        chunks.append(" ".join(window))
        if start + chunk_words >= len(words):
            break
    return chunks


def sentence_aware_chunk(text: str, *, max_words: int = 80, overlap_sentences: int = 1) -> list[str]:
    """Accumulate whole sentences up to max_words with sentence-level overlap."""
    sentences = [s for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s]
    chunks: list[str] = []
    buffer: list[str] = []
    buf_words = 0

    for sent in sentences:
        sent_len = len(sent.split())
        if buffer and buf_words + sent_len > max_words:
            chunks.append(" ".join(buffer))
            tail = buffer[-overlap_sentences:] if overlap_sentences > 0 else []
            buffer = list(tail)
            buf_words = sum(len(s.split()) for s in buffer)
        buffer.append(sent)
        buf_words += sent_len

    if buffer:
        chunks.append(" ".join(buffer))
    return chunks


def run_chunking_benchmark(
    *,
    doc_count: int = 100,
    words_per_doc: int = 300,
    chunk_words: int = 80,
    iterations: int = 5,
) -> dict[str, Any]:
    """Benchmark fixed-window and sentence-aware chunkers on identical input."""
    docs = generate_synthetic_documents(doc_count=doc_count, words_per_doc=words_per_doc)
    fixed_counts: list[int] = []
    sent_counts: list[int] = []

    def _run_fixed() -> int:
        total = sum(len(fixed_window_chunk(d, chunk_words=chunk_words)) for d in docs)
        fixed_counts.append(total)
        return total

    def _run_sentence() -> int:
        total = sum(len(sentence_aware_chunk(d, max_words=chunk_words)) for d in docs)
        sent_counts.append(total)
        return total

    fixed_res = run_timed_benchmark(
        "fixed_window_chunking",
        _run_fixed,
        iterations=iterations,
        units_per_iteration=float(doc_count),
        metadata={"doc_count": doc_count, "words_per_doc": words_per_doc, "chunk_words": chunk_words},
    )
    sent_res = run_timed_benchmark(
        "sentence_aware_chunking",
        _run_sentence,
        iterations=iterations,
        units_per_iteration=float(doc_count),
        metadata={"doc_count": doc_count, "words_per_doc": words_per_doc, "chunk_words": chunk_words},
    )
    return {
        "fixed_window": {**fixed_res.to_dict(), "total_chunks": fixed_counts[-1]},
        "sentence_aware": {**sent_res.to_dict(), "total_chunks": sent_counts[-1]},
    }
