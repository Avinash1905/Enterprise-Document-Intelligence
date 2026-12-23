"""Language detection, script profiling, Unicode normalization, and transliteration."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from edi.nlp.base import DocumentView, NLPContext

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTISPACE_RE = re.compile(r"[ \t]+")
_MULTINEWLINE_RE = re.compile(r"\n{3,}")
_SOFT_HYPHEN_WRAP_RE = re.compile(r"([A-Za-z])-\s*\n\s*([A-Za-z])")
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

_TYPOGRAPHIC_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
        "\u00a0": " ",
        "\u00ad": "",
    }
)

_CYRILLIC_TO_LATIN: dict[str, str] = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}

_LANGUAGE_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset({"the", "and", "of", "to", "in", "is", "that", "for", "with", "on", "are", "this"}),
    "es": frozenset({"el", "la", "de", "que", "en", "los", "las", "por", "con", "para", "una", "del"}),
    "fr": frozenset({"le", "la", "les", "de", "des", "et", "est", "une", "pour", "dans", "que", "sur"}),
    "de": frozenset({"der", "die", "das", "und", "ist", "ein", "eine", "mit", "von", "für", "nicht", "auf"}),
    "it": frozenset({"il", "la", "di", "che", "per", "con", "una", "sono", "del", "nel", "gli", "non"}),
    "pt": frozenset({"de", "que", "em", "para", "com", "uma", "dos", "das", "não", "por", "mais", "como"}),
    "nl": frozenset({"de", "het", "een", "van", "en", "in", "dat", "op", "voor", "met", "zijn", "niet"}),
}

_LATIN_CHAR_HINTS: dict[str, tuple[str, ...]] = {
    "es": ("ñ", "¿", "¡", "ó", "á", "í"),
    "fr": ("ç", "œ", "ê", "è", "é", "à"),
    "de": ("ß", "ä", "ö", "ü"),
    "pt": ("ã", "õ", "ç", "ê"),
    "it": ("ì", "ò", "ù"),
}


@dataclass(frozen=True, slots=True)
class LanguagePrediction:
    """Result returned by :class:`LanguageDetector`."""

    language: str
    confidence: float
    script: str
    scores: dict[str, float]


def detect_script(text: str) -> str:
    """Identify the dominant Unicode writing script in ``text``."""
    counts: Counter[str] = Counter()
    for ch in text:
        if not ch.isalpha():
            continue
        code = ord(ch)
        if 0x0041 <= code <= 0x024F:
            counts["Latin"] += 1
        elif 0x0400 <= code <= 0x04FF:
            counts["Cyrillic"] += 1
        elif 0x0600 <= code <= 0x06FF:
            counts["Arabic"] += 1
        elif 0x0900 <= code <= 0x097F:
            counts["Devanagari"] += 1
        elif 0x0370 <= code <= 0x03FF:
            counts["Greek"] += 1
        elif 0x4E00 <= code <= 0x9FFF:
            counts["Han"] += 1
        elif 0x3040 <= code <= 0x30FF:
            counts["Kana"] += 1
        elif 0xAC00 <= code <= 0xD7AF:
            counts["Hangul"] += 1
        elif 0x0590 <= code <= 0x05FF:
            counts["Hebrew"] += 1
        else:
            counts["Other"] += 1
    if not counts:
        return "Unknown"
    return counts.most_common(1)[0][0]


def transliterate_to_ascii(text: str) -> str:
    """Transliterate accented Latin and Cyrillic text into plain ASCII."""
    out: list[str] = []
    for ch in text.translate(_TYPOGRAPHIC_MAP):
        low = ch.lower()
        if low in _CYRILLIC_TO_LATIN:
            mapped = _CYRILLIC_TO_LATIN[low]
            out.append(mapped.capitalize() if ch.isupper() and mapped else mapped)
        else:
            decomposed = unicodedata.normalize("NFKD", ch)
            stripped = decomposed.encode("ascii", "ignore").decode("ascii")
            out.append(stripped)
    return "".join(out)


class LanguageDetector:
    """Lightweight script + stopword + diacritic language identifier."""

    def __init__(self, *, default_language: str = "en") -> None:
        self._default = default_language

    def detect(self, text: str) -> LanguagePrediction:
        cleaned = text.strip()
        if not cleaned:
            return LanguagePrediction(
                language=self._default,
                confidence=0.0,
                script="Unknown",
                scores={},
            )

        script = detect_script(cleaned)
        if script == "Cyrillic":
            return LanguagePrediction("ru", 0.85, script, {"ru": 0.85})
        if script == "Arabic":
            return LanguagePrediction("ar", 0.90, script, {"ar": 0.90})
        if script == "Devanagari":
            return LanguagePrediction("hi", 0.90, script, {"hi": 0.90})
        if script == "Hangul":
            return LanguagePrediction("ko", 0.95, script, {"ko": 0.95})
        if script == "Kana":
            return LanguagePrediction("ja", 0.95, script, {"ja": 0.95})
        if script == "Han":
            return LanguagePrediction("zh", 0.90, script, {"zh": 0.90})
        if script == "Greek":
            return LanguagePrediction("el", 0.95, script, {"el": 0.95})
        if script == "Hebrew":
            return LanguagePrediction("he", 0.95, script, {"he": 0.95})

        words = [w.lower() for w in _WORD_RE.findall(cleaned)]
        if not words:
            return LanguagePrediction(self._default, 0.0, script, {})

        lower_text = cleaned.lower()
        raw_scores: dict[str, float] = {}
        for lang, stops in _LANGUAGE_STOPWORDS.items():
            hits = sum(1 for w in words if w in stops)
            score = hits / len(words)
            for hint in _LATIN_CHAR_HINTS.get(lang, ()):
                if hint in lower_text:
                    score += 0.08 * lower_text.count(hint) / max(len(words), 1)
            raw_scores[lang] = score

        total = sum(raw_scores.values())
        if total == 0.0:
            return LanguagePrediction(self._default, 0.25, script, {})

        normalized = {lang: round(val / total, 4) for lang, val in raw_scores.items()}
        best_lang, best_score = max(normalized.items(), key=lambda kv: kv[1])
        return LanguagePrediction(
            language=best_lang,
            confidence=min(1.0, best_score),
            script=script,
            scores=normalized,
        )


class TextNormalizer:
    """Normalizes Unicode representation, typography, whitespace, and broken lines."""

    def __init__(
        self,
        *,
        unicode_form: str = "NFKC",
        fix_hyphenation: bool = True,
        ascii_only: bool = False,
        lowercase: bool = False,
    ) -> None:
        if unicode_form not in {"NFC", "NFKC", "NFD", "NFKD"}:
            raise ValueError(f"Unsupported Unicode normalization form: {unicode_form}")
        self.unicode_form = unicode_form
        self.fix_hyphenation = fix_hyphenation
        self.ascii_only = ascii_only
        self.lowercase = lowercase

    def normalize(self, text: str) -> str:
        """Apply configured normalization steps to ``text``."""
        result = unicodedata.normalize(self.unicode_form, text)
        result = result.replace("\r\n", "\n").replace("\r", "\n")
        result = _ZERO_WIDTH_RE.sub("", result)
        result = _CONTROL_RE.sub("", result)
        result = result.translate(_TYPOGRAPHIC_MAP)
        if self.fix_hyphenation:
            result = _SOFT_HYPHEN_WRAP_RE.sub(r"\1\2", result)
        if self.ascii_only:
            result = transliterate_to_ascii(result)
        result = _MULTISPACE_RE.sub(" ", result)
        result = "\n".join(line.strip() for line in result.split("\n"))
        result = _MULTINEWLINE_RE.sub("\n\n", result).strip()
        if self.lowercase:
            result = result.lower()
        return result


class LanguagePipelineStage:
    """NLP pipeline stage normalizing document text and recording detected language."""

    def __init__(
        self,
        normalizer: TextNormalizer | None = None,
        detector: LanguageDetector | None = None,
    ) -> None:
        self._normalizer = normalizer or TextNormalizer()
        self._detector = detector or LanguageDetector()

    @property
    def name(self) -> str:
        return "language_normalize"

    def process(self, doc: DocumentView, context: NLPContext) -> DocumentView:
        doc.text = self._normalizer.normalize(doc.text)
        prediction = self._detector.detect(doc.text)
        doc.language = prediction.language
        doc.metadata["script"] = prediction.script
        doc.metadata["language_confidence"] = prediction.confidence
        return doc
