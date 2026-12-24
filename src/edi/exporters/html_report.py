"""Self-contained HTML report exporter with strict HTML escaping."""

from __future__ import annotations

import html
from typing import Any

from edi.exporters import ExportArtifact, build_artifact


_SEVERITY_COLORS: dict[str, str] = {
    "critical": "#991b1b",
    "high": "#b91c1c",
    "error": "#b91c1c",
    "medium": "#b45309",
    "warning": "#b45309",
    "low": "#1d4ed8",
    "info": "#475569",
}

_BASE_CSS = """
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 2rem; color: #0f172a; background: #f8fafc; }
h1, h2 { color: #0f172a; }
.cards { display: flex; flex-wrap: wrap; gap: 1rem; margin: 1rem 0 1.5rem; }
.card { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 0.9rem 1.2rem; min-width: 150px; }
.card .label { font-size: 0.78rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.04em; }
.card .value { font-size: 1.4rem; font-weight: 600; margin-top: 0.25rem; }
table { width: 100%; border-collapse: collapse; background: #ffffff; border: 1px solid #e2e8f0; }
th, td { text-align: left; padding: 0.65rem 0.8rem; border-bottom: 1px solid #e2e8f0; font-size: 0.92rem; }
th { background: #f1f5f9; font-weight: 600; }
.badge { display: inline-block; padding: 0.15rem 0.5rem; border-radius: 999px; color: #fff; font-size: 0.75rem; font-weight: 600; }
""".strip()


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _render_badge(severity: str) -> str:
    sev = severity.lower()
    color = _SEVERITY_COLORS.get(sev, "#475569")
    return f'<span class="badge" style="background:{color}">{_esc(sev.upper())}</span>'


def export_html_report(
    report: dict[str, Any],
    *,
    title: str = "Enterprise Document Intelligence Report",
) -> ExportArtifact:
    """Render metrics and findings into a standalone XSS-safe HTML document."""
    summary = _esc(report.get("summary", ""))
    metrics = report.get("metrics") or {}
    findings = report.get("findings") or []

    cards_html = []
    for key, val in sorted(metrics.items()):
        cards_html.append(
            f'<div class="card"><div class="label">{_esc(key)}</div>'
            f'<div class="value">{_esc(val)}</div></div>'
        )

    rows_html = []
    for idx, finding in enumerate(findings, start=1):
        fid = _esc(finding.get("id", f"F-{idx}"))
        badge = _render_badge(str(finding.get("severity", "info")))
        doc = _esc(finding.get("document", "-"))
        msg = _esc(finding.get("message", ""))
        rows_html.append(f"<tr><td>{fid}</td><td>{badge}</td><td>{doc}</td><td>{msg}</td></tr>")

    body_parts = [
        f"<h1>{_esc(title)}</h1>",
        f"<p>{summary}</p>" if summary else "",
        f'<div class="cards">{"".join(cards_html)}</div>' if cards_html else "",
    ]
    if rows_html:
        body_parts.append(
            "<h2>Findings</h2><table><thead><tr>"
            "<th>ID</th><th>Severity</th><th>Document</th><th>Message</th>"
            f"</tr></thead><tbody>{''.join(rows_html)}</tbody></table>"
        )
    else:
        body_parts.append("<p>No findings recorded.</p>")

    document = (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
        "<meta charset=\"utf-8\">\n"
        f"<title>{_esc(title)}</title>\n"
        f"<style>{_BASE_CSS}</style>\n"
        "</head>\n<body>\n"
        + "\n".join(part for part in body_parts if part)
        + "\n</body>\n</html>\n"
    )
    return build_artifact(
        format_name="html",
        content=document,
        media_type="text/html",
        extension=".html",
        record_count=len(findings),
        metadata={"title": title, "metric_count": len(metrics)},
    )
