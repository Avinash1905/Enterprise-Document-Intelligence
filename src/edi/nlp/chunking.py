"""Semantic, recursive, sliding-window, and layout-aware document chunkers."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from edi.nlp.base import TextSpan

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^```")
_TABLE_ROW_RE = re.compile(r"^\|.+\|\s*$")


@dataclass(frozen=True, slots=True)
class ChunkConfig:
    """Configuration shared across chunking strategies."""

    max_chars: int = 1000
    min_chars: int = 80
    overlap_chars: int = 150
    similarity_threshold: float = 0.25
    preserve_headings: bool = True

    def __post_init__(self) -> None:
        if self.max_chars <= 0:
            raise ValueError("max_chars must be positive")
        if self.min_chars < 0 or self.min_chars > self.max_chars:
            raise ValueError("min_chars must be within [0, max_chars]")
        if self.overlap_chars < 0 or self.overlap_chars >= self.max_chars:
            raise ValueError("overlap_chars must be within [0, max_chars)")
        if not (0.0 <= self.similarity_threshold <= 1.0):
            raise ValueError("similarity_threshold must be within [0, 1]")


@dataclass(frozen=True, slots=True)
class TextChunk:
    """A single indexed chunk produced from a document."""

    chunk_id: str
    doc_id: str
    index: int
    text: str
    span: TextSpan
    section_path: tuple[str, ...] = ()
    chunk_type: str = "prose"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def char_count(self) -> int:
        """Character length of the chunk text."""
        return len(self.text)


@runtime_checkable
class ChunkingStrategy(Protocol):
    """Protocol implemented by all document chunkers."""

    def chunk(self, doc_id: str, text: str) -> list[TextChunk]:
        """Split ``text`` into ordered :class:`TextChunk` instances."""
        ...


def _cosine_similarity(vec_a: Counter[str], vec_b: Counter[str]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    shared = set(vec_a) & set(vec_b)
    if not shared:
        return 0.0
    dot = sum(vec_a[t] * vec_b[t] for t in shared)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _dense_cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _tokenize_counts(text: str) -> Counter[str]:
    return Counter(tok.lower() for tok in _WORD_RE.findall(text) if len(tok) > 2)


def _split_sentences_with_offsets(text: str) -> list[tuple[str, int, int]]:
    sentences: list[tuple[str, int, int]] = []
    start = 0
    for match in _SENTENCE_SPLIT_RE.finditer(text):
        seg = text[start : match.start()].strip()
        if seg:
            local_start = text.index(seg, start)
            sentences.append((seg, local_start, local_start + len(seg)))
        start = match.end()
    tail = text[start:].strip()
    if tail:
        local_start = text.index(tail, start)
        sentences.append((tail, local_start, local_start + len(tail)))
    return sentences


def _find_offset(full_text: str, snippet: str, cursor: int) -> tuple[int, int]:
    idx = full_text.find(snippet, cursor)
    if idx == -1:
        idx = full_text.find(snippet)
    if idx == -1:
        safe = min(cursor, len(full_text))
        return safe, min(safe + len(snippet), len(full_text))
    return idx, idx + len(snippet)


class RecursiveCharacterChunker:
    """Splits text hierarchically along configurable separators with overlap."""

    DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")

    def __init__(
        self,
        config: ChunkConfig | None = None,
        separators: Sequence[str] = DEFAULT_SEPARATORS,
    ) -> None:
        self.config = config or ChunkConfig()
        self.separators = tuple(separators)

    def _split_recursive(self, text: str, sep_idx: int) -> list[str]:
        if len(text) <= self.config.max_chars:
            return [text] if text.strip() else []
        if sep_idx >= len(self.separators):
            step = self.config.max_chars - self.config.overlap_chars
            return [text[i : i + self.config.max_chars] for i in range(0, len(text), step)]
        sep = self.separators[sep_idx]
        if sep == "":
            step = self.config.max_chars - self.config.overlap_chars
            return [text[i : i + self.config.max_chars] for i in range(0, len(text), step)]
        parts = text.split(sep)
        if len(parts) == 1:
            return self._split_recursive(text, sep_idx + 1)

        pieces: list[str] = []
        buffer = ""
        for part in parts:
            candidate = f"{buffer}{sep}{part}" if buffer else part
            if len(candidate) <= self.config.max_chars:
                buffer = candidate
            else:
                if buffer.strip():
                    pieces.append(buffer)
                if len(part) > self.config.max_chars:
                    pieces.extend(self._split_recursive(part, sep_idx + 1))
                    buffer = ""
                else:
                    buffer = part
        if buffer.strip():
            pieces.append(buffer)
        return pieces

    def _apply_overlap(self, pieces: list[str]) -> list[str]:
        if self.config.overlap_chars <= 0 or len(pieces) <= 1:
            return pieces
        overlapped: list[str] = [pieces[0]]
        for idx in range(1, len(pieces)):
            prev = pieces[idx - 1]
            prefix = prev[-self.config.overlap_chars :].lstrip()
            merged = f"{prefix} {pieces[idx]}".strip()
            if len(merged) <= self.config.max_chars:
                overlapped.append(merged)
            else:
                overlapped.append(pieces[idx])
        return overlapped

    def chunk(self, doc_id: str, text: str) -> list[TextChunk]:
        if not text or not text.strip():
            return []
        raw_pieces = self._split_recursive(text, 0)
        pieces = self._apply_overlap(raw_pieces)
        chunks: list[TextChunk] = []
        cursor = 0
        for idx, piece in enumerate(pieces):
            clean = piece.strip()
            if not clean:
                continue
            start, end = _find_offset(text, raw_pieces[idx].strip(), cursor)
            cursor = max(cursor, start)
            chunks.append(
                TextChunk(
                    chunk_id=f"{doc_id}:rc:{idx}",
                    doc_id=doc_id,
                    index=len(chunks),
                    text=clean,
                    span=TextSpan(start=start, end=end, text=text[start:end]),
                    chunk_type="prose",
                    metadata={"strategy": "recursive"},
                )
            )
        return chunks


class SemanticChunker:
    """Groups adjacent sentences until semantic similarity drops below threshold."""

    def __init__(
        self,
        config: ChunkConfig | None = None,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    ) -> None:
        self.config = config or ChunkConfig()
        self._embed_fn = embed_fn

    def _adjacent_similarities(self, sentences: list[str]) -> list[float]:
        if len(sentences) <= 1:
            return []
        if self._embed_fn is not None:
            vectors = self._embed_fn(sentences)
            return [
                _dense_cosine(vectors[i], vectors[i + 1])
                for i in range(len(sentences) - 1)
            ]
        bag = [_tokenize_counts(s) for s in sentences]
        return [_cosine_similarity(bag[i], bag[i + 1]) for i in range(len(sentences) - 1)]

    def chunk(self, doc_id: str, text: str) -> list[TextChunk]:
        if not text or not text.strip():
            return []
        items = _split_sentences_with_offsets(text)
        if not items:
            return []
        sims = self._adjacent_similarities([it[0] for it in items])
        groups: list[list[tuple[str, int, int]]] = [[items[0]]]
        cur_len = len(items[0][0])

        for idx in range(1, len(items)):
            sent, _, _ = items[idx]
            sim = sims[idx - 1]
            exceeds = cur_len + 1 + len(sent) > self.config.max_chars
            topic_shift = sim < self.config.similarity_threshold and cur_len >= self.config.min_chars
            if exceeds or topic_shift:
                groups.append([items[idx]])
                cur_len = len(sent)
            else:
                groups[-1].append(items[idx])
                cur_len += 1 + len(sent)

        chunks: list[TextChunk] = []
        for idx, group in enumerate(groups):
            start = group[0][1]
            end = group[-1][2]
            combined = text[start:end].strip()
            chunks.append(
                TextChunk(
                    chunk_id=f"{doc_id}:sem:{idx}",
                    doc_id=doc_id,
                    index=idx,
                    text=combined,
                    span=TextSpan(start=start, end=end, text=combined),
                    chunk_type="semantic",
                    metadata={
                        "strategy": "semantic",
                        "sentence_count": len(group),
                    },
                )
            )
        return chunks


class LayoutAwareChunker:
    """Chunks structured documents while preserving headings, tables, and code fences."""

    def __init__(self, config: ChunkConfig | None = None) -> None:
        self.config = config or ChunkConfig()
        self._fallback = RecursiveCharacterChunker(config=self.config)

    def _parse_blocks(self, text: str) -> list[tuple[str, str, int, int, tuple[str, ...]]]:
        lines = text.splitlines(keepends=True)
        blocks: list[tuple[str, str, int, int, tuple[str, ...]]] = []
        heading_stack: list[tuple[int, str]] = []
        offset = 0
        i = 0

        while i < len(lines):
            raw = lines[i]
            stripped = raw.strip()
            if not stripped:
                offset += len(raw)
                i += 1
                continue

            heading_match = _HEADING_RE.match(stripped)
            if heading_match:
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                heading_stack = [(lvl, t) for lvl, t in heading_stack if lvl < level]
                heading_stack.append((level, title))
                offset += len(raw)
                i += 1
                continue

            path = tuple(t for _, t in heading_stack)
            if _FENCE_RE.match(stripped):
                start = offset
                buf = [raw]
                offset += len(raw)
                i += 1
                while i < len(lines):
                    buf.append(lines[i])
                    is_close = _FENCE_RE.match(lines[i].strip()) is not None
                    offset += len(lines[i])
                    i += 1
                    if is_close:
                        break
                blocks.append(("code", "".join(buf).strip(), start, offset, path))
                continue

            if _TABLE_ROW_RE.match(stripped):
                start = offset
                buf = []
                while i < len(lines) and _TABLE_ROW_RE.match(lines[i].strip()):
                    buf.append(lines[i])
                    offset += len(lines[i])
                    i += 1
                blocks.append(("table", "".join(buf).strip(), start, offset, path))
                continue

            start = offset
            buf = []
            while i < len(lines):
                cand = lines[i].strip()
                if not cand or _HEADING_RE.match(cand) or _FENCE_RE.match(cand) or _TABLE_ROW_RE.match(cand):
                    break
                buf.append(lines[i])
                offset += len(lines[i])
                i += 1
            blocks.append(("prose", "".join(buf).strip(), start, offset, path))

        return blocks

    def chunk(self, doc_id: str, text: str) -> list[TextChunk]:
        if not text or not text.strip():
            return []
        blocks = self._parse_blocks(text)
        chunks: list[TextChunk] = []

        for block_type, body, start, end, path in blocks:
            header = f"{' > '.join(path)}\n" if (self.config.preserve_headings and path) else ""
            if len(body) <= self.config.max_chars or block_type in {"table", "code"}:
                content = f"{header}{body}" if header else body
                chunks.append(
                    TextChunk(
                        chunk_id=f"{doc_id}:lay:{len(chunks)}",
                        doc_id=doc_id,
                        index=len(chunks),
                        text=content,
                        span=TextSpan(start=start, end=min(end, len(text)), text=body),
                        section_path=path,
                        chunk_type=block_type,
                        metadata={"strategy": "layout"},
                    )
                )
            else:
                for sub in self._fallback.chunk(doc_id, body):
                    sub_start = start + sub.span.start
                    sub_end = min(start + sub.span.end, len(text))
                    content = f"{header}{sub.text}" if header else sub.text
                    chunks.append(
                        TextChunk(
                            chunk_id=f"{doc_id}:lay:{len(chunks)}",
                            doc_id=doc_id,
                            index=len(chunks),
                            text=content,
                            span=TextSpan(start=sub_start, end=sub_end, text=sub.text),
                            section_path=path,
                            chunk_type=block_type,
                            metadata={"strategy": "layout", "sub_chunk": True},
                        )
                    )
        return chunks


class SlidingWindowChunker:
    """Fixed-size word-window chunker with configurable stride overlap."""

    def __init__(self, window_words: int = 160, stride_words: int = 128) -> None:
        if window_words <= 0 or stride_words <= 0 or stride_words > window_words:
            raise ValueError("Require 0 < stride_words <= window_words")
        self.window_words = window_words
        self.stride_words = stride_words

    def chunk(self, doc_id: str, text: str) -> list[TextChunk]:
        matches = list(re.finditer(r"\S+", text))
        if not matches:
            return []
        chunks: list[TextChunk] = []
        for idx, start_idx in enumerate(range(0, len(matches), self.stride_words)):
            end_idx = min(start_idx + self.window_words, len(matches))
            start_off = matches[start_idx].start()
            end_off = matches[end_idx - 1].end()
            segment = text[start_off:end_off]
            chunks.append(
                TextChunk(
                    chunk_id=f"{doc_id}:win:{idx}",
                    doc_id=doc_id,
                    index=idx,
                    text=segment,
                    span=TextSpan(start=start_off, end=end_off, text=segment),
                    chunk_type="window",
                    metadata={"strategy": "sliding_window", "word_count": end_idx - start_idx},
                )
            )
            if end_idx >= len(matches):
                break
        return chunks
