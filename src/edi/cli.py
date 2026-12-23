"""Command-line entrypoint for Enterprise Document Intelligence (``edi``)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

from .api.client import EDIAPIError, EDIClient
from .security.audit import AuditLogger, JsonlAuditStore

CLI_VERSION = "1.0.0"


def _build_client(args: argparse.Namespace) -> EDIClient:
    return EDIClient(
        base_url=args.url,
        bearer_token=args.token or os.getenv("EDI_TOKEN"),
        api_key=args.api_key or os.getenv("EDI_API_KEY"),
    )


def _cmd_health(args: argparse.Namespace) -> int:
    data = _build_client(args).health()
    print(json.dumps(data, indent=2))
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    path = Path(args.file)
    if not path.is_file():
        print(f"Error: file not found: {path}", file=sys.stderr)
        return 2
    content = path.read_text(encoding="utf-8")
    title = args.title or path.name
    tags = [t.strip() for t in args.tags.split(",") if t.strip()] if args.tags else []
    data = _build_client(args).create_document(
        title=title,
        content=content,
        document_class=args.doc_class,
        classification_level=args.classification,
        tags=tags,
    )
    print(json.dumps(data, indent=2))
    return 0


def _cmd_query(args: argparse.Namespace) -> int:
    client = _build_client(args)
    if args.stream:
        for ev in client.stream_query(args.question, top_k=args.top_k):
            if ev.event == "delta":
                print(ev.data.get("text", ""), end="", flush=True)
            elif ev.event == "report":
                print(f"\n\n[groundedness={ev.data.get('groundedness_score')}]")
        return 0

    result = client.query(
        args.question,
        top_k=args.top_k,
        enable_multi_hop=not args.no_multi_hop,
    )
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    print(result.get("answer", ""))
    citations = result.get("citations") or []
    if citations:
        print("\nSources:")
        for c in citations:
            print(f"- [{c.get('label')}] {c.get('title') or c.get('document_id')} ({c.get('document_id')})")
    return 0


def _cmd_audit_verify(args: argparse.Namespace) -> int:
    if args.file:
        logger = AuditLogger(JsonlAuditStore(args.file))
        res = logger.verify_chain()
        out = {
            "valid": res.valid,
            "checked_count": res.checked_count,
            "merkle_root": res.merkle_root,
            "broken_at_sequence": res.broken_at_sequence,
            "error": res.error,
        }
    else:
        out = _build_client(args).verify_audit()
    print(json.dumps(out, indent=2))
    return 0 if out.get("valid") else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn  # type: ignore[import-not-found]
    except ImportError:
        print("Error: install optional dependencies 'fastapi' and 'uvicorn' to run the server.", file=sys.stderr)
        return 2

    from .api.app import APIConfig, create_app
    from .api.routes_admin import build_admin_router
    from .api.routes_documents import build_documents_router
    from .api.routes_query import build_query_router

    app = create_app(
        APIConfig(jwt_secret=os.getenv("EDI_JWT_SECRET", "dev-insecure-secret-change-me")),
        router_factories=(build_documents_router, build_query_router, build_admin_router),
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _cmd_version(_args: argparse.Namespace) -> int:
    print(f"edi {CLI_VERSION}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="edi", description="Enterprise Document Intelligence CLI")
    parser.add_argument("--url", default=os.getenv("EDI_API_URL", "http://127.0.0.1:8000"), help="API base URL")
    parser.add_argument("--token", default=None, help="JWT bearer token (or EDI_TOKEN env var)")
    parser.add_argument("--api-key", default=None, help="API key (or EDI_API_KEY env var)")

    sub = parser.add_subparsers(dest="command", required=True)

    p_health = sub.add_parser("health", help="Check API health")
    p_health.set_defaults(func=_cmd_health)

    p_ingest = sub.add_parser("ingest", help="Upload a local text document")
    p_ingest.add_argument("file", help="Path to UTF-8 text file")
    p_ingest.add_argument("--title", default=None)
    p_ingest.add_argument("--doc-class", default="general")
    p_ingest.add_argument("--classification", type=int, default=1)
    p_ingest.add_argument("--tags", default="")
    p_ingest.set_defaults(func=_cmd_ingest)

    p_query = sub.add_parser("query", help="Ask a grounded RAG question")
    p_query.add_argument("question", help="Natural-language question")
    p_query.add_argument("--top-k", type=int, default=8)
    p_query.add_argument("--stream", action="store_true")
    p_query.add_argument("--no-multi-hop", action="store_true")
    p_query.add_argument("--json", action="store_true")
    p_query.set_defaults(func=_cmd_query)

    p_audit = sub.add_parser("audit-verify", help="Verify hash-chained audit log integrity")
    p_audit.add_argument("--file", default=None, help="Optional local JSONL audit file to verify offline")
    p_audit.set_defaults(func=_cmd_audit_verify)

    p_serve = sub.add_parser("serve", help="Start the FastAPI server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.set_defaults(func=_cmd_serve)

    p_ver = sub.add_parser("version", help="Print CLI version")
    p_ver.set_defaults(func=_cmd_version)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except EDIAPIError as exc:
        print(f"API error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
