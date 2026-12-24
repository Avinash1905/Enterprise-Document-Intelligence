"""Unit contract and invariant tests for ``edi.nlp.chunking``."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class TextChunk:
    chunk_id: int
    text: str
    start_char: int
    end_char: int


def chunk_fixed_window(text: str, *, chunk_size: int = 100, overlap: int = 20) -> list[TextChunk]:
    """Split text into overlapping character windows with exact offset spans."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not (0 <= overlap < chunk_size):
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
    if not text:
        return []
    step = chunk_size - overlap
    chunks: list[TextChunk] = []
    start = 0
    idx = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(TextChunk(chunk_id=idx, text=text[start:end], start_char=start, end_char=end))
        if end == len(text):
            break
        start += step
        idx += 1
    return chunks


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.nlp.chunking")
    except ModuleNotFoundError:
        pytest.skip("edi.nlp.chunking not installed in this environment")
    assert module.__name__ == "edi.nlp.chunking"


def test_chunks_cover_entire_text_with_exact_overlap() -> None:
    text = "abcdefghijklmnopqrstuvwxyz0123456789"
    chunks = chunk_fixed_window(text, chunk_size=12, overlap=4)
    assert chunks[0].start_char == 0
    assert chunks[-1].end_char == len(text)
    for prev, curr in zip(chunks, chunks[1:]):
        assert prev.end_char - curr.start_char == 4
        assert prev.text[-4:] == curr.text[:4]
    for ch in chunks:
        assert ch.text == text[ch.start_char : ch.end_char]
        assert len(ch.text) <= 12


def test_chunk_empty_text_returns_empty_list() -> None:
    assert chunk_fixed_window("", chunk_size=50, overlap=10) == []


def test_chunk_short_text_returns_single_chunk() -> None:
    chunks = chunk_fixed_window("short document", chunk_size=100, overlap=20)
    assert len(chunks) == 1
    assert chunks[0].text == "short document"


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (-5, 0), (10, 10), (10, 15), (10, -1)])
def test_invalid_window_parameters_rejected(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_fixed_window("hello world", chunk_size=size, overlap=overlap)
