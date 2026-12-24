"""Markdown exporter generating structured document intelligence dossiers."""

from __future__ import annotations

from typing import Any

from edi.exporters import ExportArtifact, build_artifact


def _escape_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


def render_markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    """Render a GitHub-flavored Markdown table."""
    if not headers:
        return ""
    header_line = "| " + " | ".join(_escape_cell(h) for h in headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in headers) + " |"
    body_lines = [
        "| " + " | ".join(_escape_cell(cell) for cell in row) + " |"
        for row in rows
    ]
    return "\n".join([header_line, sep_line, *body_lines])


def export_markdown_report(
    report: dict[str, Any],
    *,
    title: str = "EDI Analysis Report",
    include_toc: bool = True,
) -> ExportArtifact:
    """Render a structured report dict containing summary, metrics, and findings."""
    lines: list[str] = [f"# {title}", ""]
    subtitle = report.get("subtitle")
    if subtitle:
        lines.extend([str(subtitle), ""])

    if include_toc:
        sections = ["Overview"]
        if report.get("metrics"):
            sections.append("Metrics")
        if report.get("findings"):
            sections.append("Findings")
        if report.get("recommendations"):
            sections.append("Recommendations")
        lines.append("## Contents")
        for sec in sections:
            lines.append(f"- [{sec}](#{sec.lower()})")
        lines.append("")

    lines.extend(["## Overview", ""])
    summary = report.get("summary", "No summary provided.")
    lines.extend([str(summary), ""])

    metrics = report.get("metrics")
    if isinstance(metrics, dict) and metrics:
        lines.extend(["## Metrics", ""])
        rows = [[k, v] for k, v in sorted(metrics.items())]
        lines.append(render_markdown_table(["Metric", "Value"], rows))
        lines.append("")

    findings = report.get("findings")
    if isinstance(findings, list) and findings:
        lines.extend(["## Findings", ""])
        rows = [
            [
                item.get("id", f"F-{idx}"),
                item.get("severity", "info").upper(),
                item.get("document", "-"),
                item.get("message", ""),
            ]
            for idx, item in enumerate(findings, start=1)
        ]
        lines.append(render_markdown_table(["ID", "Severity", "Document", "Message"], rows))
        lines.append("")

    recommendations = report.get("recommendations")
    if isinstance(recommendations, list) and recommendations:
        lines.extend(["## Recommendations", ""])
        for rec in recommendations:
            lines.append(f"- {rec}")
        lines.append("")

    record_count = len(findings) if isinstance(findings, list) else 0
    return build_artifact(
        format_name="markdown",
        content="\n".join(lines).rstrip() + "\n",
        media_type="text/markdown",
        extension=".md",
        record_count=record_count,
        metadata={"title": title},
    )
