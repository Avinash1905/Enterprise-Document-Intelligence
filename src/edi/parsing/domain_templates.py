"""Domain parsing templates for resumes, identity documents, and financial statements."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import re

from edi.parsing.base import (
    BaseDocumentParser,
    DocumentMetadata,
    DocumentNode,
    NodeType,
    ParsedDocument,
    TableData,
)

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}")
_URL_RE = re.compile(r"https?://[^\s,;)>]+|(?:linkedin|github)\.com/[^\s,;)>]+", re.IGNORECASE)
_RESUME_SECTION_RE = re.compile(
    r"^\s*(summary|objective|profile|experience|work\s+experience|employment|education|skills|technical\s+skills|certifications?|projects?)\s*:?\s*$",
    re.IGNORECASE,
)
_YEAR_RANGE_RE = re.compile(r"\b(19|20)\d{2}\s*[-–]\s*(?:(19|20)\d{2}|present|current)\b", re.IGNORECASE)


@dataclass
class ResumeData:
    """Structured fields extracted from a resume or CV."""

    candidate_name: str | None = None
    emails: list[str] = field(default_factory=list)
    phones: list[str] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    sections: dict[str, list[str]] = field(default_factory=dict)
    estimated_years_experience: int = 0


class ResumeTemplate:
    """Extract contact info, sections, skills, and experience spans from resumes."""

    def parse(self, text: str) -> ResumeData:
        data = ResumeData()
        lines = [ln.strip() for ln in text.splitlines()]
        non_empty = [ln for ln in lines if ln]
        if non_empty and not _EMAIL_RE.search(non_empty[0]) and len(non_empty[0].split()) <= 5:
            data.candidate_name = non_empty[0]

        data.emails = list(dict.fromkeys(_EMAIL_RE.findall(text)))
        data.phones = list(dict.fromkeys(_PHONE_RE.findall(text)))
        data.urls = list(dict.fromkeys(_URL_RE.findall(text)))

        current_section = "header"
        for line in lines:
            if not line:
                continue
            sec_match = _RESUME_SECTION_RE.match(line)
            if sec_match:
                key = re.sub(r"\s+", "_", sec_match.group(1).lower())
                if "experience" in key or key == "employment":
                    key = "experience"
                elif "skill" in key:
                    key = "skills"
                current_section = key
                data.sections.setdefault(current_section, [])
                continue
            data.sections.setdefault(current_section, []).append(line)

        skill_lines = data.sections.get("skills", [])
        raw_skills: list[str] = []
        for s_line in skill_lines:
            cleaned = re.sub(r"^[-*•]\s*", "", s_line)
            if ":" in cleaned:
                cleaned = cleaned.split(":", 1)[1]
            for item in re.split(r"[,;|/]", cleaned):
                tok = item.strip()
                if 1 < len(tok) <= 40:
                    raw_skills.append(tok)
        data.skills = list(dict.fromkeys(raw_skills))

        # Estimate experience from earliest and latest year tokens in experience section.
        exp_text = "\n".join(data.sections.get("experience", []))
        years: list[int] = []
        for match in _YEAR_RANGE_RE.finditer(exp_text):
            for y_str in re.findall(r"(?:19|20)\d{2}", match.group(0)):
                years.append(int(y_str))
        if len(years) >= 2:
            data.estimated_years_experience = max(0, max(years) - min(years))
        return data


def _mrz_check_digit(value: str) -> int:
    weights = (7, 3, 1)
    total = 0
    for idx, ch in enumerate(value.upper()):
        if "0" <= ch <= "9":
            num = ord(ch) - ord("0")
        elif "A" <= ch <= "Z":
            num = ord(ch) - ord("A") + 10
        else:
            num = 0
        total += num * weights[idx % 3]
    return total % 10


def parse_mrz_td3(line1: str, line2: str) -> dict[str, object] | None:
    """Parse ICAO 9303 TD3 passport MRZ lines and verify check digits."""
    l1 = line1.strip().upper()
    l2 = line2.strip().upper()
    if len(l1) != 44 or len(l2) != 44 or not l1.startswith("P"):
        return None

    issuing_country = l1[2:5].replace("<", "")
    name_block = l1[5:44]
    parts = name_block.split("<<", 1)
    surname = parts[0].replace("<", " ").strip()
    given_names = parts[1].replace("<", " ").strip() if len(parts) > 1 else ""

    doc_num = l2[0:9]
    doc_cd = l2[9]
    nationality = l2[10:13].replace("<", "")
    dob = l2[13:19]
    dob_cd = l2[19]
    sex = l2[20].replace("<", "")
    expiry = l2[21:27]
    expiry_cd = l2[27]

    checks = {
        "document_number": doc_cd.isdigit() and _mrz_check_digit(doc_num) == int(doc_cd),
        "date_of_birth": dob_cd.isdigit() and _mrz_check_digit(dob) == int(dob_cd),
        "expiry_date": expiry_cd.isdigit() and _mrz_check_digit(expiry) == int(expiry_cd),
    }

    return {
        "document_type": "passport",
        "issuing_country": issuing_country,
        "surname": surname,
        "given_names": given_names,
        "document_number": doc_num.replace("<", ""),
        "nationality": nationality,
        "date_of_birth": dob,
        "sex": sex,
        "expiry_date": expiry,
        "checksums_valid": all(checks.values()),
        "checksum_details": checks,
    }


@dataclass
class IdentityDocumentData:
    """Structured fields extracted from a passport, license, or national ID."""

    document_type: str = "unknown"
    full_name: str | None = None
    document_number: str | None = None
    date_of_birth: str | None = None
    expiry_date: str | None = None
    issuing_country: str | None = None
    mrz_checksums_valid: bool | None = None
    fields: dict[str, str] = field(default_factory=dict)


class IdentityDocumentTemplate:
    """Parse MRZ-bearing passports and labeled ID card text."""

    _FIELD_PATTERNS = {
        "full_name": re.compile(r"(?:name|full\s+name|surname)\s*[:]?\s*([A-Za-z][A-Za-z\s'\-]{2,60})", re.IGNORECASE),
        "document_number": re.compile(r"(?:passport|license|licence|id|document)\s*(?:no\.?|number|#)?\s*[:]?\s*([A-Z0-9\-]{5,24})", re.IGNORECASE),
        "date_of_birth": re.compile(r"(?:dob|date\s+of\s+birth|birth\s+date)\s*[:]?\s*(\d{4}[-/]\d{2}[-/]\d{2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})", re.IGNORECASE),
        "expiry_date": re.compile(r"(?:exp(?:iry|ires|iration)?(?:\s+date)?)\s*[:]?\s*(\d{4}[-/]\d{2}[-/]\d{2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})", re.IGNORECASE),
        "issuing_country": re.compile(r"(?:country|nationality|issued\s+by)\s*[:]?\s*([A-Za-z\s]{2,40})", re.IGNORECASE),
    }

    def parse(self, text: str) -> IdentityDocumentData:
        result = IdentityDocumentData()
        low = text.lower()
        if "passport" in low:
            result.document_type = "passport"
        elif "driver" in low or "licence" in low or "license" in low:
            result.document_type = "driver_license"
        elif "national id" in low or "identity card" in low:
            result.document_type = "national_id"

        # Check for 2-line TD3 MRZ.
        lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) == 44]
        if len(lines) >= 2:
            mrz = parse_mrz_td3(lines[0], lines[1])
            if mrz is not None:
                result.document_type = "passport"
                result.issuing_country = str(mrz["issuing_country"])
                result.document_number = str(mrz["document_number"])
                result.date_of_birth = str(mrz["date_of_birth"])
                result.expiry_date = str(mrz["expiry_date"])
                result.full_name = f"{mrz['given_names']} {mrz['surname']}".strip()
                result.mrz_checksums_valid = bool(mrz["checksums_valid"])
                return result

        for field_name, pattern in self._FIELD_PATTERNS.items():
            match = pattern.search(text)
            if match:
                val = match.group(1).strip()
                setattr(result, field_name, val)
                result.fields[field_name] = val
        return result


_FIN_LINE_RE = re.compile(
    r"^\s*([A-Za-z][A-Za-z0-9\s,&()'/\-]{2,60}?)\s{2,}"
    r"(\(?[\$€£¥₹]?\s*-?\d{1,3}(?:,\d{3})*(?:\.\d+)?\)?)"
    r"(?:\s{2,}(\(?[\$€£¥₹]?\s*-?\d{1,3}(?:,\d{3})*(?:\.\d+)?\)?))?\s*$"
)


def _parse_accounting_amount(raw: str) -> Decimal | None:
    s = raw.strip()
    negative = s.startswith("(") and s.endswith(")")
    cleaned = re.sub(r"[\(\)\$€£¥₹,\s]", "", s)
    try:
        val = Decimal(cleaned)
    except InvalidOperation:
        return None
    return -abs(val) if negative else val


@dataclass
class FinancialStatementData:
    """Structured financial statement metrics and balance checks."""

    statement_type: str = "unknown"
    scale_unit: str = "units"
    currency: str = "USD"
    line_items: dict[str, tuple[Decimal, Decimal | None]] = field(default_factory=dict)
    checks: dict[str, bool] = field(default_factory=dict)


class FinancialStatementTemplate:
    """Parse balance sheets, income statements, and cash flow statements."""

    def parse(self, text: str) -> FinancialStatementData:
        low = text.lower()
        data = FinancialStatementData()
        if "balance sheet" in low or ("total assets" in low and "total liabilities" in low):
            data.statement_type = "balance_sheet"
        elif "income statement" in low or "statement of operations" in low or "net income" in low:
            data.statement_type = "income_statement"
        elif "cash flow" in low:
            data.statement_type = "cash_flow"

        if "in billions" in low:
            data.scale_unit = "billions"
        elif "in millions" in low:
            data.scale_unit = "millions"
        elif "in thousands" in low:
            data.scale_unit = "thousands"

        for symbol, code in (("€", "EUR"), ("£", "GBP"), ("¥", "JPY"), ("₹", "INR"), ("$", "USD")):
            if symbol in text:
                data.currency = code
                break

        for line in text.splitlines():
            match = _FIN_LINE_RE.match(line)
            if not match:
                continue
            label = re.sub(r"\s+", " ", match.group(1)).strip().lower()
            curr_val = _parse_accounting_amount(match.group(2))
            prev_val = _parse_accounting_amount(match.group(3)) if match.group(3) else None
            if curr_val is not None:
                data.line_items[label] = (curr_val, prev_val)

        # Accounting identity validation for balance sheets.
        if data.statement_type == "balance_sheet":
            assets = data.line_items.get("total assets")
            liab = data.line_items.get("total liabilities")
            equity = data.line_items.get("total equity") or data.line_items.get("stockholders' equity")
            if assets and liab and equity:
                data.checks["assets_equal_liabilities_plus_equity"] = abs(
                    assets[0] - (liab[0] + equity[0])
                ) <= Decimal("1")
        return data


class DomainTemplateParser(BaseDocumentParser):
    """Auto-route text into Resume, Identity Document, or Financial Statement templates."""

    parser_name = "domain_templates"
    mime_types = ("application/x-edi-template",)
    extensions = (".resume", ".idcard", ".fin")

    def __init__(self) -> None:
        self.resume_template = ResumeTemplate()
        self.id_template = IdentityDocumentTemplate()
        self.fin_template = FinancialStatementTemplate()

    def _detect_domain(self, text: str, source_name: str | None) -> str:
        if source_name:
            low_name = source_name.lower()
            if low_name.endswith(".resume"):
                return "resume"
            if low_name.endswith(".idcard"):
                return "identity"
            if low_name.endswith(".fin"):
                return "financial"
        low = text.lower()
        if any(k in low for k in ("balance sheet", "income statement", "total assets", "cash flow")):
            return "financial"
        if any(k in low for k in ("passport", "date of birth", "driver license", "national id")):
            return "identity"
        return "resume"

    def _parse_impl(
        self,
        data: bytes,
        *,
        source_name: str | None,
        mime_type: str,
    ) -> ParsedDocument:
        text = data.decode("utf-8", errors="replace")
        domain = self._detect_domain(text, source_name)
        nodes: list[DocumentNode] = []

        if domain == "financial":
            fin = self.fin_template.parse(text)
            rows = [
                [label, str(vals[0]), str(vals[1]) if vals[1] is not None else ""]
                for label, vals in fin.line_items.items()
            ]
            nodes.append(
                DocumentNode(
                    node_type=NodeType.TABLE,
                    table=TableData(name=fin.statement_type, headers=["line_item", "current", "prior"], rows=rows),
                )
            )
            meta_extra: dict[str, object] = {
                "domain": "financial",
                "statement_type": fin.statement_type,
                "scale_unit": fin.scale_unit,
                "currency": fin.currency,
                "checks": fin.checks,
            }
        elif domain == "identity":
            ident = self.id_template.parse(text)
            for k, v in (
                ("document_type", ident.document_type),
                ("full_name", ident.full_name),
                ("document_number", ident.document_number),
                ("date_of_birth", ident.date_of_birth),
                ("expiry_date", ident.expiry_date),
                ("issuing_country", ident.issuing_country),
            ):
                if v:
                    nodes.append(DocumentNode(node_type=NodeType.KEY_VALUE, text=v, attributes={"key": k}))
            meta_extra = {"domain": "identity", "mrz_checksums_valid": ident.mrz_checksums_valid}
        else:
            res = self.resume_template.parse(text)
            if res.candidate_name:
                nodes.append(DocumentNode(node_type=NodeType.HEADING, text=res.candidate_name, level=1))
            if res.skills:
                nodes.append(
                    DocumentNode(
                        node_type=NodeType.LIST,
                        children=[DocumentNode(node_type=NodeType.LIST_ITEM, text=s) for s in res.skills],
                        attributes={"section": "skills"},
                    )
                )
            meta_extra = {
                "domain": "resume",
                "emails": res.emails,
                "phones": res.phones,
                "urls": res.urls,
                "estimated_years_experience": res.estimated_years_experience,
            }

        return ParsedDocument(
            metadata=DocumentMetadata(title=f"Parsed {domain.title()}", mime_type=mime_type, source_name=source_name, extra=meta_extra),
            nodes=nodes,
            parser_name=f"domain_{domain}",
        )
