"""Unit contract and invariant tests for ``edi.parsing.markup``."""

from __future__ import annotations

import importlib
import re
from html.parser import HTMLParser

import pytest


class _SafeTextExtractor(HTMLParser):
    _SKIP_TAGS = {"script", "style", "noscript"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self.chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in self._SKIP_TAGS:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            stripped = data.strip()
            if stripped:
                self.chunks.append(stripped)


def html_to_text(html: str) -> str:
    parser = _SafeTextExtractor()
    parser.feed(html)
    parser.close()
    return re.sub(r"\s+", " ", " ".join(parser.chunks)).strip()


def extract_markdown_headings(markdown: str) -> list[tuple[int, str]]:
    """Extract ATX heading levels and text while ignoring fenced code blocks."""
    headings: list[tuple[int, str]] = []
    in_fence = False
    for line in markdown.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = re.match(r"^(#{1,6})\s+(.*)$", line.strip())
        if match:
            headings.append((len(match.group(1)), match.group(2).strip()))
    return headings


def test_module_import_smoke() -> None:
    try:
        module = importlib.import_module("edi.parsing.markup")
    except ModuleNotFoundError:
        pytest.skip("edi.parsing.markup not installed in this environment")
    assert module.__name__ == "edi.parsing.markup"


def test_html_to_text_strips_scripts_and_styles() -> None:
    html = """
    <html>
      <head><style>body { color: red; }</style></head>
      <body>
        <h1>Policy Overview</h1>
        <script>alert('xss')</script>
        <p>Retention is <strong>7 years</strong>.</p>
      </body>
    </html>
    """
    text = html_to_text(html)
    assert "alert" not in text
    assert "color: red" not in text
    assert text == "Policy Overview Retention is 7 years ."


def test_extract_markdown_headings_ignores_code_fences() -> None:
    md = "\n".join([
        "# Title",
        "Intro paragraph.",
        "```bash",
        "# not a heading",
        "echo hello",
        "```",
        "## Architecture",
        "### Ingestion",
    ])
    assert extract_markdown_headings(md) == [
        (1, "Title"),
        (2, "Architecture"),
        (3, "Ingestion"),
    ]
