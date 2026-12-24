"""Multilingual document normalization, script detection, and queue routing recipe."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable


_STOPWORD_PROFILES: dict[str, frozenset[str]] = {
    "en": frozenset({"the", "and", "of", "to", "in", "for", "with", "that", "this"}),
    "es": frozenset({"el", "la", "de", "que", "y", "en", "los", "las", "por", "para"}),
    "fr": frozenset({"le", "la", "les", "de", "des", "et", "dans", "pour", "sur", "est"}),
    "de": frozenset({"der", "die", "das", "und", "ist", "in", "für", "mit", "von", "zu"}),
}

_PIPELINE_ROUTES: dict[str, str] = {
    "en": "pipeline.latin.en",
    "es": "pipeline.latin.es",
    "fr": "pipeline.latin.fr",
    "de": "pipeline.latin.de",
    "ar": "pipeline.rtl.ar",
    "zh": "pipeline.cjk.zh",
    "ja": "pipeline.cjk.ja",
    "ru": "pipeline.cyrillic.ru",
}

_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


@dataclass(frozen=True)
class RawMultilingualDoc:
    """Incoming document payload prior to Unicode normalization and routing."""

    doc_id: str
    text: str
    hint_language: str | None = None


@dataclass(frozen=True)
class RoutedDocument:
    """Normalized document tagged with script, detected language, and target queue."""

    doc_id: str
    normalized_text: str
    script: str
    language: str
    confidence: float
    target_queue: str
    rtl: bool


@dataclass
class MultilingualIngestReport:
    """Aggregate report returned after routing a batch of multilingual documents."""

    documents: list[RoutedDocument] = field(default_factory=list)
    language_counts: dict[str, int] = field(default_factory=dict)
    script_counts: dict[str, int] = field(default_factory=dict)


def normalize_unicode(text: str) -> str:
    """Apply NFC normalization and collapse redundant control/whitespace sequences."""
    nfc = unicodedata.normalize("NFC", text)
    cleaned = "".join(ch if ch in ("\n", "\t") or unicodedata.category(ch) != "Cc" else " " for ch in nfc)
    return re.sub(r"[ \t]+", " ", cleaned).strip()


def detect_script(text: str) -> str:
    """Detect dominant Unicode writing script from character code points."""
    counts: Counter[str] = Counter()
    for ch in text:
        code = ord(ch)
        if 0x0600 <= code <= 0x06FF:
            counts["arabic"] += 1
        elif 0x0400 <= code <= 0x04FF:
            counts["cyrillic"] += 1
        elif 0x3040 <= code <= 0x30FF:
            counts["kana"] += 1
        elif 0x4E00 <= code <= 0x9FFF:
            counts["han"] += 1
        elif ch.isalpha():
            counts["latin"] += 1
    if not counts:
        return "unknown"
    return counts.most_common(1)[0][0]


def detect_language(text: str, script: str, hint: str | None = None) -> tuple[str, float]:
    """Identify ISO 639-1 language code using script mapping and stopword density."""
    if hint and hint.lower() in _PIPELINE_ROUTES:
        return hint.lower(), 0.99
    if script == "arabic":
        return "ar", 0.95
    if script == "cyrillic":
        return "ru", 0.85
    if script == "kana":
        return "ja", 0.95
    if script == "han":
        return "zh", 0.90

    words = [w.lower() for w in _WORD_RE.findall(text)]
    if not words:
        return "en", 0.25
    best_lang = "en"
    best_score = 0.0
    for lang, stopwords in _STOPWORD_PROFILES.items():
        hits = sum(1 for w in words if w in stopwords)
        score = hits / len(words)
        if score > best_score:
            best_score = score
            best_lang = lang
    confidence = round(min(0.95, max(0.35, best_score * 3.0)), 4)
    return best_lang, confidence


def ingest_multilingual_batch(documents: Iterable[RawMultilingualDoc]) -> MultilingualIngestReport:
    """Normalize, classify, and route a batch of multilingual documents."""
    routed: list[RoutedDocument] = []
    lang_counts: Counter[str] = Counter()
    script_counts: Counter[str] = Counter()

    for doc in documents:
        normalized = normalize_unicode(doc.text)
        script = detect_script(normalized)
        language, confidence = detect_language(normalized, script, hint=doc.hint_language)
        queue = _PIPELINE_ROUTES.get(language, "pipeline.fallback")
        rtl = script == "arabic"
        routed.append(
            RoutedDocument(
                doc_id=doc.doc_id,
                normalized_text=normalized,
                script=script,
                language=language,
                confidence=confidence,
                target_queue=queue,
                rtl=rtl,
            )
        )
        lang_counts[language] += 1
        script_counts[script] += 1

    return MultilingualIngestReport(
        documents=routed,
        language_counts=dict(sorted(lang_counts.items())),
        script_counts=dict(sorted(script_counts.items())),
    )
