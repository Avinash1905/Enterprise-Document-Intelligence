"""SARIF 2.1.0 exporter for integrating EDI findings with code-scanning UIs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterable

from edi.exporters import ExportArtifact, build_artifact


_LEVEL_MAP: dict[str, str] = {
    "critical": "error",
    "high": "error",
    "error": "error",
    "medium": "warning",
    "warning": "warning",
    "low": "note",
    "info": "note",
    "note": "note",
}


@dataclass(frozen=True)
class SarifFinding:
    """Normalized finding converted into a SARIF 2.1.0 result entry."""

    rule_id: str
    message: str
    uri: str
    severity: str = "warning"
    start_line: int = 1
    start_column: int = 1
    rule_description: str | None = None


def export_sarif(
    findings: Iterable[SarifFinding],
    *,
    tool_name: str = "enterprise-document-intelligence",
    tool_version: str = "1.0.0",
    information_uri: str = "https://github.com/example/enterprise-document-intelligence",
) -> ExportArtifact:
    """Serialize findings into a SARIF v2.1.0 JSON ExportArtifact."""
    finding_list = list(findings)
    rules_by_id: dict[str, dict[str, object]] = {}
    results: list[dict[str, object]] = []

    for item in finding_list:
        level = _LEVEL_MAP.get(item.severity.lower(), "warning")
        if item.rule_id not in rules_by_id:
            rules_by_id[item.rule_id] = {
                "id": item.rule_id,
                "shortDescription": {"text": item.rule_description or item.rule_id},
                "defaultConfiguration": {"level": level},
            }
        results.append(
            {
                "ruleId": item.rule_id,
                "level": level,
                "message": {"text": item.message},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": item.uri},
                            "region": {
                                "startLine": max(1, int(item.start_line)),
                                "startColumn": max(1, int(item.start_column)),
                            },
                        }
                    }
                ],
            }
        )

    sarif_doc = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": tool_name,
                        "version": tool_version,
                        "informationUri": information_uri,
                        "rules": [rules_by_id[k] for k in sorted(rules_by_id)],
                    }
                },
                "results": results,
            }
        ],
    }

    content = json.dumps(sarif_doc, indent=2, sort_keys=False)
    return build_artifact(
        format_name="sarif",
        content=content,
        media_type="application/sarif+json",
        extension=".sarif",
        record_count=len(results),
        metadata={"sarif_version": "2.1.0", "rule_count": len(rules_by_id)},
    )
