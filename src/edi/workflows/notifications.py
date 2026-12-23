"""HMAC-signed webhook dispatcher and notification template rendering."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Mapping

_TPL_VAR = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")


@dataclass(frozen=True)
class NotificationTemplate:
    """Reusable subject/body template for email, Slack, or webhook alerts."""

    template_id: str
    channel: str  # email | slack | webhook
    subject: str
    body: str

    def render(self, variables: Mapping[str, object]) -> tuple[str, str]:
        def _sub(match: re.Match[str]) -> str:
            key = match.group(1)
            if key not in variables:
                raise KeyError(f"Template '{self.template_id}' missing variable '{key}'")
            return str(variables[key])

        return _TPL_VAR.sub(_sub, self.subject), _TPL_VAR.sub(_sub, self.body)


class NotificationRegistry:
    """Stores and renders named notification templates."""

    def __init__(self) -> None:
        self._templates: dict[str, NotificationTemplate] = {}

    def register(self, template: NotificationTemplate) -> None:
        self._templates[template.template_id] = template

    def render(self, template_id: str, variables: Mapping[str, object]) -> tuple[str, str]:
        tpl = self._templates.get(template_id)
        if tpl is None:
            raise KeyError(f"Unknown notification template: '{template_id}'")
        return tpl.render(variables)

    @classmethod
    def with_defaults(cls) -> "NotificationRegistry":
        reg = cls()
        reg.register(
            NotificationTemplate(
                template_id="document.ingested",
                channel="webhook",
                subject="Document ingested: {{document_id}}",
                body="Tenant {{tenant_id}} ingested '{{title}}' ({{chunks}} chunks).",
            )
        )
        reg.register(
            NotificationTemplate(
                template_id="sla.breached",
                channel="slack",
                subject="SLA Breach: {{schedule_id}}",
                body="Schedule {{schedule_id}} breached {{breach_type}} ({{measured}}s > {{threshold}}s).",
            )
        )
        reg.register(
            NotificationTemplate(
                template_id="compliance.hold_placed",
                channel="email",
                subject="Legal hold activated: {{hold_id}}",
                body="A legal hold was placed by {{actor_id}} for tenant {{tenant_id}}: {{reason}}",
            )
        )
        return reg


def sign_webhook_payload(secret: str, body: bytes, *, timestamp: int | None = None) -> str:
    """Produce a ``t=<unix>,v1=<hex>`` HMAC-SHA256 webhook signature header."""
    ts = int(timestamp if timestamp is not None else time.time())
    signed = f"{ts}.".encode("ascii") + body
    sig = hmac.new(secret.encode("utf-8"), signed, hashlib.sha256).hexdigest()
    return f"t={ts},v1={sig}"


def verify_webhook_signature(
    secret: str,
    body: bytes,
    header: str,
    *,
    tolerance_seconds: int = 300,
    now: int | None = None,
) -> bool:
    """Verify HMAC signature and guard against replay attacks beyond ``tolerance_seconds``."""
    parts: dict[str, str] = {}
    for item in header.split(","):
        if "=" in item:
            k, v = item.strip().split("=", 1)
            parts[k] = v
    if "t" not in parts or "v1" not in parts:
        return False
    try:
        ts = int(parts["t"])
    except ValueError:
        return False
    current = int(now if now is not None else time.time())
    if abs(current - ts) > tolerance_seconds:
        return False
    expected = hmac.new(
        secret.encode("utf-8"),
        f"{ts}.".encode("ascii") + body,
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(expected, parts["v1"])


@dataclass(frozen=True)
class WebhookSubscription:
    """Subscriber endpoint configuration for outbound domain events."""

    subscription_id: str
    tenant_id: str
    url: str
    secret: str
    event_types: frozenset[str] = frozenset({"*"})
    active: bool = True
    max_retries: int = 3

    def matches(self, tenant_id: str, event_type: str) -> bool:
        return self.active and self.tenant_id == tenant_id and (
            "*" in self.event_types or event_type in self.event_types
        )


@dataclass(frozen=True)
class WebhookDelivery:
    """Recorded attempt outcome for an outbound webhook event."""

    delivery_id: str
    subscription_id: str
    event_type: str
    url: str
    attempts: int
    status_code: int | None
    delivered: bool
    error: str = ""
    timestamp: float = field(default_factory=time.time)


HttpSender = Callable[[str, bytes, Mapping[str, str], float], int]


def _default_urllib_sender(url: str, body: bytes, headers: Mapping[str, str], timeout: float) -> int:
    req = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)


class WebhookDispatcher:
    """Fans out signed JSON events to matching tenant webhook subscriptions."""

    def __init__(
        self,
        *,
        sender: HttpSender | None = None,
        timeout_seconds: float = 10.0,
        base_backoff_seconds: float = 0.05,
    ) -> None:
        self._sender = sender or _default_urllib_sender
        self.timeout_seconds = timeout_seconds
        self.base_backoff_seconds = base_backoff_seconds
        self._subscriptions: dict[str, WebhookSubscription] = {}
        self.deliveries: list[WebhookDelivery] = []

    def subscribe(self, sub: WebhookSubscription) -> None:
        self._subscriptions[sub.subscription_id] = sub

    def unsubscribe(self, subscription_id: str) -> bool:
        return self._subscriptions.pop(subscription_id, None) is not None

    def dispatch(
        self,
        *,
        tenant_id: str,
        event_type: str,
        payload: Mapping[str, object],
    ) -> list[WebhookDelivery]:
        targets = [s for s in self._subscriptions.values() if s.matches(tenant_id, event_type)]
        results: list[WebhookDelivery] = []

        for sub in targets:
            delivery_id = f"dlv_{secrets.token_hex(6)}"
            envelope = {
                "id": delivery_id,
                "type": event_type,
                "tenant_id": tenant_id,
                "created_at": int(time.time()),
                "data": dict(payload),
            }
            body = json.dumps(envelope, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
            sig_header = sign_webhook_payload(sub.secret, body)
            headers = {
                "Content-Type": "application/json",
                "X-EDI-Event": event_type,
                "X-EDI-Delivery": delivery_id,
                "X-EDI-Signature": sig_header,
            }

            status_code: int | None = None
            last_error = ""
            delivered = False
            attempts = 0

            for attempt in range(1, max(1, sub.max_retries) + 1):
                attempts = attempt
                try:
                    status_code = self._sender(sub.url, body, headers, self.timeout_seconds)
                    if 200 <= status_code < 300:
                        delivered = True
                        last_error = ""
                        break
                    last_error = f"HTTP {status_code}"
                    if 400 <= status_code < 500 and status_code not in {408, 429}:
                        break
                except Exception as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                if attempt < sub.max_retries and self.base_backoff_seconds > 0:
                    time.sleep(self.base_backoff_seconds * (2 ** (attempt - 1)))

            record = WebhookDelivery(
                delivery_id=delivery_id,
                subscription_id=sub.subscription_id,
                event_type=event_type,
                url=sub.url,
                attempts=attempts,
                status_code=status_code,
                delivered=delivered,
                error=last_error,
            )
            self.deliveries.append(record)
            results.append(record)
        return results
