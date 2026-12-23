"""Contract clause segmentation, obligation mining, and key-date extractor."""

from __future__ import annotations

from dataclasses import dataclass, field
import re

from edi.parsing.base import (
    BaseDocumentParser,
    DocumentMetadata,
    DocumentNode,
    NodeType,
    ParsedDocument,
)

_CLAUSE_HEADER_RE = re.compile(
    r"^\s*(?:(?:section|article)\s+([IVXLC]+|\d+(?:\.\d+)*)[:.\-\s]+|(\d+(?:\.\d+)+|\d+[.)])\s+)"
    r"([A-Z][A-Za-z0-9\s,/\-&()'’]{2,80})?$",
    re.MULTILINE,
)

_CLAUSE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "confidentiality": ("confidential", "non-disclosure", "nda", "proprietary information"),
    "termination": ("termination", "terminate", "for cause", "for convenience"),
    "indemnification": ("indemnif", "hold harmless", "defend"),
    "limitation_of_liability": ("limitation of liability", "consequential damages", "liability cap", "aggregate liability"),
    "payment": ("payment", "fees", "invoic", "net 30", "net 60", "late fee"),
    "intellectual_property": ("intellectual property", "copyright", "patent", "license grant", "work made for hire"),
    "governing_law": ("governing law", "jurisdiction", "venue", "choice of law"),
    "dispute_resolution": ("arbitration", "mediation", "dispute resolution"),
    "force_majeure": ("force majeure", "act of god", "beyond reasonable control"),
    "renewal": ("auto-renew", "automatic renewal", "renewal term"),
    "data_privacy": ("personal data", "gdpr", "ccpa", "data protection", "privacy"),
    "warranty": ("warrant", "as is", "merchantability", "fitness for a particular purpose"),
}

_OBLIGATION_SENTENCE_RE = re.compile(
    r"([^.!?\n]{10,240}\b(?P<modal>shall\s+not|must\s+not|will\s+not|shall|must|agrees?\s+to|is\s+obligated\s+to)\b[^.!?\n]{5,240}[.!?]?)",
    re.IGNORECASE,
)

_DATE_PAT = r"(?:\d{4}[-/]\d{2}[-/]\d{2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4})"
_EFFECTIVE_DATE_RE = re.compile(rf"(?:effective\s+date|dated\s+as\s+of|effective\s+as\s+of)[^A-Za-z0-9]{{0,20}}({_DATE_PAT})", re.IGNORECASE)
_EXPIRY_DATE_RE = re.compile(rf"(?:expiration\s+date|expires?\s+on|terminates?\s+on|end\s+date)[^A-Za-z0-9]{{0,20}}({_DATE_PAT})", re.IGNORECASE)
_NOTICE_PERIOD_RE = re.compile(r"\b(\d{1,3})\s*(?:\([a-z\s]+\)\s*)?(days?|months?)\s+(?:prior\s+)?(?:written\s+)?notice\b", re.IGNORECASE)
_TERM_LENGTH_RE = re.compile(r"\b(?:initial\s+term|term\s+of\s+this\s+agreement)[^.\n]{0,40}?(\d{1,2})\s*(years?|months?)\b", re.IGNORECASE)
_RISK_FLAGS: dict[str, str] = {
    "unlimited liability": "unlimited_liability",
    "sole discretion": "unilateral_discretion",
    "automatically renew": "auto_renewal",
    "auto-renew": "auto_renewal",
    "irrevocable": "irrevocable_right",
    "perpetual": "perpetual_obligation",
    "without cause": "termination_without_cause",
}


@dataclass
class ContractObligation:
    """Actionable obligation or prohibition extracted from a contract clause."""

    actor: str
    modal: str
    statement: str
    is_prohibition: bool
    clause_id: str | None = None


@dataclass
class ContractClause:
    """Segmented contract section classified by legal topic."""

    clause_id: str
    title: str
    clause_type: str
    text: str
    obligations: list[ContractObligation] = field(default_factory=list)
    risk_flags: list[str] = field(default_factory=list)


@dataclass
class ContractExtraction:
    """Aggregated contract analysis result."""

    effective_date: str | None = None
    expiration_date: str | None = None
    initial_term: str | None = None
    notice_period: str | None = None
    governing_law: str | None = None
    clauses: list[ContractClause] = field(default_factory=list)
    obligations: list[ContractObligation] = field(default_factory=list)
    risk_flags: list[str] = field(default_factory=list)


def classify_clause(title: str, body: str) -> str:
    """Classify a clause based on title priority then body keyword frequency."""
    title_low = title.lower()
    body_low = body.lower()
    for c_type, cues in _CLAUSE_KEYWORDS.items():
        if any(cue in title_low for cue in cues):
            return c_type

    best_type = "general"
    best_hits = 0
    for c_type, cues in _CLAUSE_KEYWORDS.items():
        hits = sum(body_low.count(cue) for cue in cues)
        if hits > best_hits:
            best_hits = hits
            best_type = c_type
    return best_type


def _infer_actor(sentence: str, modal: str) -> str:
    idx = sentence.lower().find(modal.lower())
    prefix = sentence[:idx].strip() if idx > 0 else ""
    if not prefix:
        return "unspecified"
    words = prefix.split()
    return " ".join(words[-4:]).strip(",;:")


def extract_obligations(text: str, *, clause_id: str | None = None) -> list[ContractObligation]:
    obligations: list[ContractObligation] = []
    seen: set[str] = set()
    for match in _OBLIGATION_SENTENCE_RE.finditer(text):
        stmt = re.sub(r"\s+", " ", match.group(1)).strip()
        if stmt in seen:
            continue
        seen.add(stmt)
        modal = match.group("modal").lower()
        is_prohibition = "not" in modal
        obligations.append(
            ContractObligation(
                actor=_infer_actor(stmt, modal),
                modal=modal,
                statement=stmt,
                is_prohibition=is_prohibition,
                clause_id=clause_id,
            )
        )
    return obligations


def extract_contract(text: str) -> ContractExtraction:
    """Segment a contract document into clauses, obligations, dates, and risk flags."""
    result = ContractExtraction()

    eff = _EFFECTIVE_DATE_RE.search(text)
    if eff:
        result.effective_date = eff.group(1).strip()
    exp = _EXPIRY_DATE_RE.search(text)
    if exp:
        result.expiration_date = exp.group(1).strip()
    term = _TERM_LENGTH_RE.search(text)
    if term:
        result.initial_term = f"{term.group(1)} {term.group(2).lower()}"
    notice = _NOTICE_PERIOD_RE.search(text)
    if notice:
        result.notice_period = f"{notice.group(1)} {notice.group(2).lower()}"

    gov_match = re.search(r"governed\s+by\s+(?:the\s+)?laws?\s+of\s+(?:the\s+)?(?:State\s+of\s+)?([A-Z][A-Za-z\s]{2,40})", text)
    if gov_match:
        result.governing_law = gov_match.group(1).strip(" .;,")

    matches = list(_CLAUSE_HEADER_RE.finditer(text))
    if not matches:
        body = text.strip()
        if body:
            c_type = classify_clause("", body)
            obls = extract_obligations(body, clause_id="1")
            flags = [flag for phrase, flag in _RISK_FLAGS.items() if phrase in body.lower()]
            result.clauses.append(
                ContractClause(
                    clause_id="1",
                    title="Full Agreement",
                    clause_type=c_type,
                    text=body,
                    obligations=obls,
                    risk_flags=flags,
                )
            )
            result.obligations.extend(obls)
            result.risk_flags.extend(flags)
        return result

    all_flags: set[str] = set()
    for idx, match in enumerate(matches):
        clause_id = (match.group(1) or match.group(2) or str(idx + 1)).rstrip(".)")
        title = (match.group(3) or "").strip()
        body_start = match.end()
        body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[body_start:body_end].strip()
        if not body and not title:
            continue

        c_type = classify_clause(title, body)
        obls = extract_obligations(body, clause_id=clause_id)
        low = f"{title} {body}".lower()
        flags = [flag for phrase, flag in _RISK_FLAGS.items() if phrase in low]
        all_flags.update(flags)

        clause = ContractClause(
            clause_id=clause_id,
            title=title or c_type.replace("_", " ").title(),
            clause_type=c_type,
            text=body,
            obligations=obls,
            risk_flags=flags,
        )
        result.clauses.append(clause)
        result.obligations.extend(obls)

    result.risk_flags = sorted(all_flags)
    return result


class ContractParser(BaseDocumentParser):
    """Parse contract text into clause AST nodes, obligations, and extracted key dates."""

    parser_name = "contract"
    mime_types = ("application/x-edi-contract",)
    extensions = (".contract",)

    def _parse_impl(
        self,
        data: bytes,
        *,
        source_name: str | None,
        mime_type: str,
    ) -> ParsedDocument:
        text = data.decode("utf-8", errors="replace")
        extraction = extract_contract(text)

        nodes: list[DocumentNode] = []
        for key, value in (
            ("effective_date", extraction.effective_date),
            ("expiration_date", extraction.expiration_date),
            ("initial_term", extraction.initial_term),
            ("notice_period", extraction.notice_period),
            ("governing_law", extraction.governing_law),
        ):
            if value:
                nodes.append(DocumentNode(node_type=NodeType.KEY_VALUE, text=value, attributes={"key": key}))

        for clause in extraction.clauses:
            nodes.append(
                DocumentNode(
                    node_type=NodeType.CLAUSE,
                    text=clause.text,
                    attributes={
                        "clause_id": clause.clause_id,
                        "title": clause.title,
                        "clause_type": clause.clause_type,
                        "risk_flags": clause.risk_flags,
                        "obligations": [
                            {
                                "actor": o.actor,
                                "modal": o.modal,
                                "statement": o.statement,
                                "is_prohibition": o.is_prohibition,
                            }
                            for o in clause.obligations
                        ],
                    },
                )
            )

        metadata = DocumentMetadata(
            title="Contract Analysis",
            created_at=extraction.effective_date,
            mime_type=mime_type,
            source_name=source_name,
            extra={
                "clause_count": len(extraction.clauses),
                "obligation_count": len(extraction.obligations),
                "risk_flags": extraction.risk_flags,
            },
        )
        return ParsedDocument(metadata=metadata, nodes=nodes, parser_name="contract")
