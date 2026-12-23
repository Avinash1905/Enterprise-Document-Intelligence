"""JWT (HS256) and hashed API-key authentication with principal and auth context models."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass, field
from typing import Mapping, Sequence


class AuthenticationError(PermissionError):
    """Raised when credentials are missing, malformed, expired, or invalid."""


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    try:
        return base64.urlsafe_b64decode((data + padding).encode("ascii"))
    except Exception as exc:
        raise AuthenticationError("Invalid base64url token encoding") from exc


@dataclass(frozen=True)
class Principal:
    """Authenticated caller identity (human user or service account)."""

    subject_id: str
    tenant_id: str
    roles: frozenset[str] = frozenset()
    scopes: frozenset[str] = frozenset()
    department: str = ""
    clearance_level: int = 1
    is_service: bool = False
    attributes: Mapping[str, object] = field(default_factory=dict)

    def has_scope(self, scope: str) -> bool:
        return "*" in self.scopes or scope in self.scopes

    def has_role(self, role: str) -> bool:
        return role in self.roles


@dataclass(frozen=True)
class AuthContext:
    """Per-request authentication metadata bound to a verified principal."""

    principal: Principal
    auth_method: str  # jwt | api_key
    token_id: str
    issued_at: int
    expires_at: int | None = None
    request_id: str = ""


class JWTService:
    """Pure-stdlib HS256 JWT issuer and verifier with strict claim validation."""

    def __init__(
        self,
        secret: str | bytes,
        *,
        issuer: str = "edi-auth",
        audience: str = "edi-api",
        clock_skew_seconds: int = 30,
    ) -> None:
        self._secret = secret.encode("utf-8") if isinstance(secret, str) else secret
        if len(self._secret) < 16:
            raise ValueError("JWT secret must be at least 16 bytes")
        self.issuer = issuer
        self.audience = audience
        self.clock_skew_seconds = max(0, clock_skew_seconds)

    def _sign(self, signing_input: bytes) -> str:
        digest = hmac.new(self._secret, signing_input, hashlib.sha256).digest()
        return _b64url_encode(digest)

    def issue(
        self,
        principal: Principal,
        *,
        ttl_seconds: int = 3600,
        now: int | None = None,
        extra_claims: Mapping[str, object] | None = None,
    ) -> str:
        ts = int(now if now is not None else time.time())
        header = {"alg": "HS256", "typ": "JWT"}
        payload: dict[str, object] = {
            "iss": self.issuer,
            "aud": self.audience,
            "sub": principal.subject_id,
            "tid": principal.tenant_id,
            "jti": secrets.token_hex(12),
            "iat": ts,
            "nbf": ts,
            "exp": ts + max(1, ttl_seconds),
            "roles": sorted(principal.roles),
            "scopes": sorted(principal.scopes),
            "dept": principal.department,
            "clr": principal.clearance_level,
            "svc": principal.is_service,
        }
        if extra_claims:
            payload.update(extra_claims)

        header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8"))
        payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        sig_b64 = self._sign(signing_input)
        return f"{header_b64}.{payload_b64}.{sig_b64}"

    def verify(self, token: str, *, now: int | None = None, request_id: str = "") -> AuthContext:
        parts = token.strip().split(".")
        if len(parts) != 3:
            raise AuthenticationError("JWT must have three dot-separated segments")
        header_b64, payload_b64, sig_b64 = parts

        try:
            header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
            payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AuthenticationError("Malformed JWT JSON payload") from exc

        if header.get("alg") != "HS256":
            raise AuthenticationError("Unsupported JWT signing algorithm")

        expected_sig = self._sign(f"{header_b64}.{payload_b64}".encode("ascii"))
        if not hmac.compare_digest(expected_sig, sig_b64):
            raise AuthenticationError("Invalid JWT signature")

        ts = int(now if now is not None else time.time())
        if payload.get("iss") != self.issuer:
            raise AuthenticationError("Invalid JWT issuer")

        aud = payload.get("aud")
        aud_ok = (aud == self.audience) or (isinstance(aud, list) and self.audience in aud)
        if not aud_ok:
            raise AuthenticationError("Invalid JWT audience")

        exp = payload.get("exp")
        if not isinstance(exp, (int, float)) or ts > exp + self.clock_skew_seconds:
            raise AuthenticationError("JWT has expired")

        nbf = payload.get("nbf")
        if isinstance(nbf, (int, float)) and ts + self.clock_skew_seconds < nbf:
            raise AuthenticationError("JWT is not yet valid")

        sub = payload.get("sub")
        tid = payload.get("tid")
        if not sub or not tid:
            raise AuthenticationError("JWT missing required subject or tenant claims")

        principal = Principal(
            subject_id=str(sub),
            tenant_id=str(tid),
            roles=frozenset(str(r) for r in payload.get("roles", ())),
            scopes=frozenset(str(s) for s in payload.get("scopes", ())),
            department=str(payload.get("dept", "")),
            clearance_level=int(payload.get("clr", 1)),
            is_service=bool(payload.get("svc", False)),
        )
        return AuthContext(
            principal=principal,
            auth_method="jwt",
            token_id=str(payload.get("jti", "")),
            issued_at=int(payload.get("iat", ts)),
            expires_at=int(exp),
            request_id=request_id,
        )


@dataclass(frozen=True)
class APIKeyRecord:
    """Stored metadata for a hashed API key (never stores plaintext secret)."""

    key_id: str
    prefix: str
    secret_hash: str
    principal: Principal
    created_at: int
    expires_at: int | None = None
    revoked: bool = False


class APIKeyStore:
    """In-memory hashed API-key store with prefix lookup and revocation."""

    def __init__(self, *, pepper: str = "") -> None:
        self._pepper = pepper.encode("utf-8")
        self._by_id: dict[str, APIKeyRecord] = {}
        self._by_prefix: dict[str, list[str]] = {}

    def _hash_key(self, raw_key: str) -> str:
        return hmac.new(self._pepper, raw_key.encode("utf-8"), hashlib.sha256).hexdigest()

    def create(
        self,
        principal: Principal,
        *,
        ttl_seconds: int | None = None,
        now: int | None = None,
    ) -> tuple[str, APIKeyRecord]:
        ts = int(now if now is not None else time.time())
        key_id = f"key_{secrets.token_hex(6)}"
        prefix = f"edi_{secrets.token_hex(4)}"
        raw_key = f"{prefix}.{secrets.token_urlsafe(24)}"
        record = APIKeyRecord(
            key_id=key_id,
            prefix=prefix,
            secret_hash=self._hash_key(raw_key),
            principal=principal,
            created_at=ts,
            expires_at=(ts + ttl_seconds) if ttl_seconds is not None else None,
        )
        self._by_id[key_id] = record
        self._by_prefix.setdefault(prefix, []).append(key_id)
        return raw_key, record

    def revoke(self, key_id: str) -> bool:
        record = self._by_id.get(key_id)
        if record is None:
            return False
        self._by_id[key_id] = APIKeyRecord(
            key_id=record.key_id,
            prefix=record.prefix,
            secret_hash=record.secret_hash,
            principal=record.principal,
            created_at=record.created_at,
            expires_at=record.expires_at,
            revoked=True,
        )
        return True

    def verify(self, raw_key: str, *, now: int | None = None, request_id: str = "") -> AuthContext:
        if "." not in raw_key:
            raise AuthenticationError("Malformed API key format")
        prefix = raw_key.split(".", 1)[0]
        candidate_ids = self._by_prefix.get(prefix, ())
        computed = self._hash_key(raw_key)
        ts = int(now if now is not None else time.time())

        for kid in candidate_ids:
            rec = self._by_id[kid]
            if hmac.compare_digest(rec.secret_hash, computed):
                if rec.revoked:
                    raise AuthenticationError("API key has been revoked")
                if rec.expires_at is not None and ts > rec.expires_at:
                    raise AuthenticationError("API key has expired")
                return AuthContext(
                    principal=rec.principal,
                    auth_method="api_key",
                    token_id=rec.key_id,
                    issued_at=rec.created_at,
                    expires_at=rec.expires_at,
                    request_id=request_id,
                )
        raise AuthenticationError("Invalid API key")


class Authenticator:
    """Authenticates incoming requests using Bearer JWT or X-API-Key headers."""

    def __init__(self, jwt_service: JWTService, api_keys: APIKeyStore | None = None) -> None:
        self.jwt_service = jwt_service
        self.api_keys = api_keys or APIKeyStore()

    def authenticate_headers(
        self,
        headers: Mapping[str, str],
        *,
        required_scopes: Sequence[str] = (),
        request_id: str = "",
    ) -> AuthContext:
        lower = {k.lower(): v for k, v in headers.items()}
        auth_header = lower.get("authorization", "").strip()
        api_key = lower.get("x-api-key", "").strip()

        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()
            ctx = self.jwt_service.verify(token, request_id=request_id)
        elif api_key:
            ctx = self.api_keys.verify(api_key, request_id=request_id)
        else:
            raise AuthenticationError("Missing authentication credentials")

        missing = [s for s in required_scopes if not ctx.principal.has_scope(s)]
        if missing:
            raise AuthenticationError(f"Missing required scopes: {', '.join(missing)}")
        return ctx
