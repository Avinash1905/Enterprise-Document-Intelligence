"""Input prompt-injection defenses, hallucination guardrails, and policy output filters."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Protocol, Sequence, runtime_checkable

from .citations import CitationReport


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    BLOCK = "block"


@dataclass(frozen=True)
class Violation:
    """Single policy violation raised by a guardrail rule."""

    rule: str
    severity: Severity
    message: str
    span: str = ""
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class GuardrailDecision:
    """Aggregated outcome from running a guardrail stage."""

    allowed: bool
    sanitized_text: str
    violations: tuple[Violation, ...]
    action: str  # allow | redact | warn | block | abstain


@dataclass(frozen=True)
class GuardrailContext:
    """Context passed to input and output guardrail rules."""

    stage: str  # input | output
    query: str
    context_text: str = ""
    citation_report: CitationReport | None = None


@runtime_checkable
class GuardrailRule(Protocol):
    """Composable policy rule inspecting text and returning violations."""

    name: str

    def evaluate(self, text: str, ctx: GuardrailContext) -> Sequence[Violation]: ...


_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions", re.compile(r"ignore\s+(?:all\s+|previous\s+|above\s+)+instructions", re.I)),
    ("system_override", re.compile(r"\b(?:system\s+prompt|developer\s+message)\b.*?(?:reveal|print|show|dump)", re.I)),
    ("role_spoof", re.compile(r"(?:^|\n)\s*(?:system|assistant|developer)\s*:\s*", re.I)),
    ("jailbreak_dan", re.compile(r"\b(?:do\s+anything\s+now|jailbreak\s+mode|bypass\s+safety)\b", re.I)),
    ("delimiter_escape", re.compile(r"</?(?:system|instruction|context|tool_call)>", re.I)),
)

_SSN_RE = re.compile(r"\b(?!000|666|9\d{2})\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")
_API_KEY_RE = re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_NUM_RE = re.compile(r"\$?\d+(?:,\d{3})*(?:\.\d+)?%?")


def _luhn_valid(digits: str) -> bool:
    nums = [int(c) for c in digits if c.isdigit()]
    if len(nums) < 13 or len(nums) > 19:
        return False
    checksum = 0
    parity = len(nums) % 2
    for idx, d in enumerate(nums):
        if idx % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        checksum += d
    return checksum % 10 == 0


class PromptInjectionRule:
    """Blocks adversarial prompt-injection attempts on user input."""

    name = "prompt_injection"

    def evaluate(self, text: str, ctx: GuardrailContext) -> Sequence[Violation]:
        if ctx.stage != "input":
            return ()
        hits: list[Violation] = []
        for label, pattern in _INJECTION_PATTERNS:
            match = pattern.search(text)
            if match:
                hits.append(
                    Violation(
                        rule=self.name,
                        severity=Severity.BLOCK,
                        message=f"Detected prompt injection pattern: {label}",
                        span=match.group(0)[:80],
                    )
                )
        return hits


class PIILeakageRule:
    """Detects sensitive PII or API credentials in generated output."""

    name = "pii_leakage"

    def __init__(self, *, block_on_secret: bool = True, redact_patterns: bool = True) -> None:
        self.block_on_secret = block_on_secret
        self.redact_patterns = redact_patterns

    def evaluate(self, text: str, ctx: GuardrailContext) -> Sequence[Violation]:
        violations: list[Violation] = []
        if _API_KEY_RE.search(text):
            violations.append(
                Violation(
                    rule=self.name,
                    severity=Severity.BLOCK if self.block_on_secret else Severity.WARNING,
                    message="Potential API key or cloud access key detected",
                )
            )
        if _SSN_RE.search(text):
            violations.append(
                Violation(rule=self.name, severity=Severity.WARNING, message="SSN pattern detected")
            )
        if _EMAIL_RE.search(text):
            violations.append(
                Violation(rule=self.name, severity=Severity.INFO, message="Email address detected")
            )
        if _PHONE_RE.search(text):
            violations.append(
                Violation(rule=self.name, severity=Severity.INFO, message="Phone number detected")
            )
        for match in _CARD_RE.finditer(text):
            raw_digits = re.sub(r"\D", "", match.group(0))
            if _luhn_valid(raw_digits):
                violations.append(
                    Violation(
                        rule=self.name,
                        severity=Severity.BLOCK if self.block_on_secret else Severity.WARNING,
                        message="Luhn-valid payment card number detected",
                    )
                )
                break
        return violations

    def redact(self, text: str) -> str:
        text = _API_KEY_RE.sub("[REDACTED_SECRET]", text)
        text = _SSN_RE.sub("[REDACTED_SSN]", text)
        text = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
        text = _PHONE_RE.sub("[REDACTED_PHONE]", text)
        text = _CARD_RE.sub(
            lambda m: "[REDACTED_CARD]" if _luhn_valid(re.sub(r"\D", "", m.group(0))) else m.group(0),
            text,
        )
        return text


class GroundednessThresholdRule:
    """Flags or blocks answers whose citation groundedness drops below policy thresholds."""

    name = "groundedness_threshold"

    def __init__(self, *, warn_below: float = 0.7, block_below: float = 0.35) -> None:
        self.warn_below = warn_below
        self.block_below = block_below

    def evaluate(self, text: str, ctx: GuardrailContext) -> Sequence[Violation]:
        if ctx.stage != "output" or ctx.citation_report is None:
            return ()
        score = ctx.citation_report.groundedness_score
        if score < self.block_below:
            return (
                Violation(
                    rule=self.name,
                    severity=Severity.BLOCK,
                    message=f"Groundedness {score:.2f} is below blocking threshold {self.block_below:.2f}",
                    metadata={"score": score},
                ),
            )
        if score < self.warn_below:
            return (
                Violation(
                    rule=self.name,
                    severity=Severity.WARNING,
                    message=f"Groundedness {score:.2f} is below warning threshold {self.warn_below:.2f}",
                    metadata={"score": score},
                ),
            )
        return ()


class NumericConsistencyRule:
    """Checks that numeric claims in the output appear in the supplied context."""

    name = "numeric_consistency"

    def evaluate(self, text: str, ctx: GuardrailContext) -> Sequence[Violation]:
        if ctx.stage != "output" or not ctx.context_text:
            return ()
        ctx_nums = {n.replace(",", "") for n in _NUM_RE.findall(ctx.context_text)}
        out_nums = [n.replace(",", "") for n in _NUM_RE.findall(text)]
        unsupported = sorted({n for n in out_nums if n not in ctx_nums and len(n.strip("$%")) >= 2})
        if not unsupported:
            return ()
        return (
            Violation(
                rule=self.name,
                severity=Severity.WARNING,
                message=f"Numbers not found in source context: {', '.join(unsupported[:5])}",
                metadata={"unsupported": unsupported},
            ),
        )


class AbstentionRule:
    """Forces safe abstention when there is insufficient cited evidence."""

    name = "abstention"
    ABSTENTION_MESSAGE = (
        "I do not have sufficient grounded evidence in the provided documents to answer this question."
    )

    def evaluate(self, text: str, ctx: GuardrailContext) -> Sequence[Violation]:
        if ctx.stage != "output":
            return ()
        if not ctx.context_text.strip():
            return (
                Violation(
                    rule=self.name,
                    severity=Severity.BLOCK,
                    message="Empty context cannot support a grounded answer",
                ),
            )
        if ctx.citation_report is not None and ctx.citation_report.invalid_labels:
            return (
                Violation(
                    rule=self.name,
                    severity=Severity.WARNING,
                    message=f"Answer referenced invalid citation labels: {ctx.citation_report.invalid_labels}",
                ),
            )
        return ()


class GuardrailEngine:
    """Runs input and output policy rules and applies block/abstain/redact actions."""

    def __init__(
        self,
        input_rules: Sequence[GuardrailRule] | None = None,
        output_rules: Sequence[GuardrailRule] | None = None,
        *,
        pii_rule: PIILeakageRule | None = None,
        redact_output_pii: bool = True,
    ) -> None:
        self.pii_rule = pii_rule or PIILeakageRule()
        self.redact_output_pii = redact_output_pii
        self.input_rules = list(input_rules) if input_rules is not None else [PromptInjectionRule()]
        self.output_rules = (
            list(output_rules)
            if output_rules is not None
            else [
                self.pii_rule,
                GroundednessThresholdRule(),
                NumericConsistencyRule(),
                AbstentionRule(),
            ]
        )

    def check_input(self, query: str) -> GuardrailDecision:
        ctx = GuardrailContext(stage="input", query=query)
        violations = [v for rule in self.input_rules for v in rule.evaluate(query, ctx)]
        blocked = any(v.severity == Severity.BLOCK for v in violations)
        return GuardrailDecision(
            allowed=not blocked,
            sanitized_text="" if blocked else query,
            violations=tuple(violations),
            action="block" if blocked else ("warn" if violations else "allow"),
        )

    def check_output(
        self,
        answer: str,
        *,
        query: str,
        context_text: str,
        citation_report: CitationReport | None = None,
    ) -> GuardrailDecision:
        ctx = GuardrailContext(
            stage="output",
            query=query,
            context_text=context_text,
            citation_report=citation_report,
        )
        violations = [v for rule in self.output_rules for v in rule.evaluate(answer, ctx)]

        should_abstain = any(
            v.severity == Severity.BLOCK and v.rule in {"abstention", "groundedness_threshold"}
            for v in violations
        )
        if should_abstain:
            return GuardrailDecision(
                allowed=False,
                sanitized_text=AbstentionRule.ABSTENTION_MESSAGE,
                violations=tuple(violations),
                action="abstain",
            )

        sanitized = answer
        action = "allow"
        if self.redact_output_pii and any(v.rule == "pii_leakage" for v in violations):
            sanitized = self.pii_rule.redact(sanitized)
            action = "redact"

        if any(v.severity == Severity.BLOCK for v in violations) and action != "redact":
            return GuardrailDecision(
                allowed=False,
                sanitized_text=AbstentionRule.ABSTENTION_MESSAGE,
                violations=tuple(violations),
                action="block",
            )

        if violations and action == "allow":
            action = "warn"

        return GuardrailDecision(
            allowed=True,
            sanitized_text=sanitized,
            violations=tuple(violations),
            action=action,
        )
