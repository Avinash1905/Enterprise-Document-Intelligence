"""PII, PHI, and PCI detection with checksum validation and span masking."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from edi.nlp.base import Annotation, DocumentView, NLPContext, TextSpan


class SensitivityCategory(str, Enum):
    """Regulatory sensitivity grouping for detected spans."""

    PII = "PII"
    PHI = "PHI"
    PCI = "PCI"
    SECRET = "SECRET"


class MaskingStrategy(str, Enum):
    """Supported transformation rules for redacting sensitive spans."""

    REDACT = "redact"
    PARTIAL = "partial"
    HASH = "hash"
    TOKENIZE = "tokenize"
    TAG = "tag"


@dataclass(frozen=True, slots=True)
class PIIMatch:
    """Single validated sensitive data detection."""

    kind: str
    category: SensitivityCategory
    span: TextSpan
    confidence: float
    validated: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class MaskingResult:
    """Output of applying masking rules to a source string."""

    masked_text: str
    matches: tuple[PIIMatch, ...]
    token_vault: dict[str, str] = field(default_factory=dict)

    def unmask(self) -> str:
        """Restore tokenized values when :attr:`MaskingStrategy.TOKENIZE` was used."""
        restored = self.masked_text
        for token, original in self.token_vault.items():
            restored = restored.replace(token, original)
        return restored


@dataclass(frozen=True, slots=True)
class _PIIRule:
    kind: str
    category: SensitivityCategory
    pattern: re.Pattern[str]
    base_confidence: float
    context_words: tuple[str, ...] = ()
    validator_name: str | None = None


def luhn_check(value: str) -> bool:
    """Validate a payment card number string using the Luhn checksum algorithm."""
    digits = [int(ch) for ch in value if ch.isdigit()]
    if not (13 <= len(digits) <= 19):
        return False
    if len(set(digits)) == 1:
        return False
    total = 0
    for idx, digit in enumerate(reversed(digits)):
        if idx % 2 == 1:
            doubled = digit * 2
            total += doubled - 9 if doubled > 9 else doubled
        else:
            total += digit
    return total % 10 == 0


def iban_mod97_check(value: str) -> bool:
    """Validate an IBAN using ISO 13616 MOD-97 arithmetic."""
    compact = re.sub(r"\s+", "", value).upper()
    if not (15 <= len(compact) <= 34) or not re.match(r"^[A-Z]{2}\d{2}[A-Z0-9]+$", compact):
        return False
    rearranged = compact[4:] + compact[:4]
    expanded = "".join(str(ord(ch) - 55) if ch.isalpha() else ch for ch in rearranged)
    return int(expanded) % 97 == 1


def _validate_ssn(value: str) -> bool:
    digits = re.sub(r"\D", "", value)
    if len(digits) != 9:
        return False
    area, group, serial = digits[:3], digits[3:5], digits[5:]
    if area in {"000", "666"} or area.startswith("9"):
        return False
    return group != "00" and serial != "0000"


_VALIDATORS = {
    "luhn": luhn_check,
    "iban": iban_mod97_check,
    "ssn": _validate_ssn,
}


class PIIDetector:
    """Detects PII, PHI, PCI, and secret tokens with validation and context scoring."""

    DEFAULT_RULES: tuple[_PIIRule, ...] = (
        _PIIRule(
            kind="CREDIT_CARD",
            category=SensitivityCategory.PCI,
            pattern=re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
            base_confidence=0.90,
            context_words=("card", "visa", "mastercard", "amex", "payment", "cc"),
            validator_name="luhn",
        ),
        _PIIRule(
            kind="IBAN",
            category=SensitivityCategory.PCI,
            pattern=re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,4})?\b"),
            base_confidence=0.88,
            context_words=("iban", "bank", "wire", "account", "transfer"),
            validator_name="iban",
        ),
        _PIIRule(
            kind="SSN",
            category=SensitivityCategory.PII,
            pattern=re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
            base_confidence=0.92,
            context_words=("ssn", "social", "security", "taxpayer"),
            validator_name="ssn",
        ),
        _PIIRule(
            kind="EMAIL",
            category=SensitivityCategory.PII,
            pattern=re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
            base_confidence=0.97,
        ),
        _PIIRule(
            kind="PHONE",
            category=SensitivityCategory.PII,
            pattern=re.compile(
                r"(?<!\w)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\w)"
            ),
            base_confidence=0.86,
            context_words=("phone", "tel", "call", "mobile", "fax", "contact"),
        ),
        _PIIRule(
            kind="MRN",
            category=SensitivityCategory.PHI,
            pattern=re.compile(r"\bMRN[:#\s-]*([A-Z0-9]{6,12})\b", re.IGNORECASE),
            base_confidence=0.91,
            context_words=("patient", "medical", "record", "hospital", "diagnosis"),
        ),
        _PIIRule(
            kind="DOB",
            category=SensitivityCategory.PHI,
            pattern=re.compile(
                r"\b(?:DOB|Date of Birth)[:\s]+(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})\b",
                re.IGNORECASE,
            ),
            base_confidence=0.93,
        ),
        _PIIRule(
            kind="IPV4",
            category=SensitivityCategory.PII,
            pattern=re.compile(
                r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
                r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b"
            ),
            base_confidence=0.82,
            context_words=("ip", "host", "address", "client", "remote"),
        ),
        _PIIRule(
            kind="API_KEY",
            category=SensitivityCategory.SECRET,
            pattern=re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,})\b"),
            base_confidence=0.98,
        ),
    )

    def __init__(self, *, context_window: int = 40) -> None:
        self._context_window = context_window

    def _context_boost(self, text: str, start: int, end: int, words: tuple[str, ...]) -> float:
        if not words:
            return 0.0
        left = max(0, start - self._context_window)
        right = min(len(text), end + self._context_window)
        snippet = text[left:right].lower()
        return 0.06 if any(w in snippet for w in words) else 0.0

    def detect(
        self,
        text: str,
        *,
        categories: Sequence[SensitivityCategory] | None = None,
    ) -> list[PIIMatch]:
        """Scan ``text`` and return non-overlapping validated PII/PHI/PCI matches."""
        allowed = set(categories) if categories is not None else None
        raw_matches: list[PIIMatch] = []
        for rule in self.DEFAULT_RULES:
            if allowed is not None and rule.category not in allowed:
                continue
            for match in rule.pattern.finditer(text):
                value = match.group(0)
                if rule.validator_name is not None:
                    validator = _VALIDATORS[rule.validator_name]
                    if not validator(value):
                        continue
                boost = self._context_boost(text, match.start(), match.end(), rule.context_words)
                confidence = min(1.0, rule.base_confidence + boost)
                raw_matches.append(
                    PIIMatch(
                        kind=rule.kind,
                        category=rule.category,
                        span=TextSpan(start=match.start(), end=match.end(), text=value),
                        confidence=round(confidence, 4),
                        validated=True,
                    )
                )
        return _resolve_pii_overlaps(raw_matches)


def _resolve_pii_overlaps(matches: Sequence[PIIMatch]) -> list[PIIMatch]:
    ranked = sorted(matches, key=lambda m: (-m.span.length, -m.confidence, m.span.start))
    kept: list[PIIMatch] = []
    for candidate in ranked:
        if any(existing.span.overlaps(candidate.span) for existing in kept):
            continue
        kept.append(candidate)
    return sorted(kept, key=lambda m: (m.span.start, m.span.end))


class PIIMasker:
    """Applies configurable masking strategies to detected sensitive spans."""

    def __init__(
        self,
        detector: PIIDetector | None = None,
        *,
        default_strategy: MaskingStrategy = MaskingStrategy.TAG,
        per_kind_strategy: dict[str, MaskingStrategy] | None = None,
        hash_salt: str = "edi-pii-salt",
    ) -> None:
        self._detector = detector or PIIDetector()
        self._default_strategy = default_strategy
        self._per_kind_strategy = dict(per_kind_strategy or {})
        self._hash_salt = hash_salt

    def _mask_value(
        self,
        match: PIIMatch,
        strategy: MaskingStrategy,
        vault: dict[str, str],
        reverse_vault: dict[tuple[str, str], str],
    ) -> str:
        raw = match.span.text
        if strategy is MaskingStrategy.REDACT:
            return "█" * len(raw)
        if strategy is MaskingStrategy.TAG:
            return f"[{match.kind}]"
        if strategy is MaskingStrategy.HASH:
            digest = hashlib.sha256(f"{self._hash_salt}:{raw}".encode("utf-8")).hexdigest()[:12]
            return f"<HASH:{match.kind}:{digest}>"
        if strategy is MaskingStrategy.TOKENIZE:
            key = (match.kind, raw)
            if key not in reverse_vault:
                token = f"<{match.kind}_{len(reverse_vault) + 1:04d}>"
                reverse_vault[key] = token
                vault[token] = raw
            return reverse_vault[key]
        # PARTIAL masking keeps only the last 4 alphanumeric characters visible.
        if len(raw) <= 4:
            return "*" * len(raw)
        return "*" * (len(raw) - 4) + raw[-4:]

    def mask(
        self,
        text: str,
        *,
        categories: Sequence[SensitivityCategory] | None = None,
    ) -> MaskingResult:
        matches = self._detector.detect(text, categories=categories)
        if not matches:
            return MaskingResult(masked_text=text, matches=())
        vault: dict[str, str] = {}
        reverse_vault: dict[tuple[str, str], str] = {}
        parts: list[str] = []
        cursor = 0
        for match in matches:
            parts.append(text[cursor : match.span.start])
            strategy = self._per_kind_strategy.get(match.kind, self._default_strategy)
            parts.append(self._mask_value(match, strategy, vault, reverse_vault))
            cursor = match.span.end
        parts.append(text[cursor:])
        return MaskingResult(
            masked_text="".join(parts),
            matches=tuple(matches),
            token_vault=vault,
        )


class PIIMaskingStage:
    """NLP pipeline stage that annotates and optionally masks PII in documents."""

    def __init__(self, masker: PIIMasker, *, replace_text: bool = False) -> None:
        self._masker = masker
        self._replace_text = replace_text

    @property
    def name(self) -> str:
        return "pii_masking"

    def process(self, doc: DocumentView, context: NLPContext) -> DocumentView:
        result = self._masker.mask(doc.text)
        for match in result.matches:
            doc.add_annotation(
                Annotation(
                    kind="pii",
                    label=match.kind,
                    span=match.span,
                    confidence=match.confidence,
                    source=self.name,
                    metadata={"category": match.category.value, "validated": match.validated},
                )
            )
        doc.metadata["pii_count"] = len(result.matches)
        if self._replace_text:
            doc.text = result.masked_text
            doc.metadata["pii_masked"] = True
        return doc
