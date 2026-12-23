"""Field-level authenticated encryption with key rotation and structured PII redaction."""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Sequence


class DecryptionError(ValueError):
    """Raised when ciphertext is malformed, tampered with, or uses an unknown key."""


class KeyRing:
    """Versioned symmetric key ring supporting seamless rotation."""

    def __init__(self, active_key_id: str, keys: Mapping[str, bytes]) -> None:
        if active_key_id not in keys:
            raise ValueError(f"Active key '{active_key_id}' not present in key ring")
        for kid, raw in keys.items():
            if len(raw) < 32:
                raise ValueError(f"Key '{kid}' must be at least 32 bytes")
        self._active = active_key_id
        self._keys: dict[str, bytes] = dict(keys)

    @property
    def active_key_id(self) -> str:
        return self._active

    def get(self, key_id: str) -> bytes:
        key = self._keys.get(key_id)
        if key is None:
            raise DecryptionError(f"Unknown encryption key id: '{key_id}'")
        return key

    def rotate(self, new_key_id: str, new_key: bytes | None = None) -> bytes:
        raw = new_key if new_key is not None else secrets.token_bytes(32)
        if len(raw) < 32:
            raise ValueError("Rotated key must be at least 32 bytes")
        self._keys[new_key_id] = raw
        self._active = new_key_id
        return raw


def _derive_subkey(master: bytes, label: bytes) -> bytes:
    return hmac.new(master, label, hashlib.sha256).digest()


def _keystream(enc_key: bytes, nonce: bytes, length: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < length:
        block = hashlib.sha256(enc_key + nonce + counter.to_bytes(8, "big")).digest()
        out.extend(block)
        counter += 1
    return bytes(out[:length])


class FieldCipher:
    """Encrypts individual string fields into ``enc:v1:<kid>:<nonce>:<ct>:<mac>`` envelopes."""

    PREFIX = "enc:v1"

    def __init__(self, key_ring: KeyRing) -> None:
        self.key_ring = key_ring

    def encrypt(self, plaintext: str, *, associated_data: str = "") -> str:
        kid = self.key_ring.active_key_id
        master = self.key_ring.get(kid)
        enc_key = _derive_subkey(master, b"edi-field-enc-v1")
        mac_key = _derive_subkey(master, b"edi-field-mac-v1")

        nonce = secrets.token_bytes(16)
        raw = plaintext.encode("utf-8")
        stream = _keystream(enc_key, nonce, len(raw))
        ct = bytes(a ^ b for a, b in zip(raw, stream))

        aad = associated_data.encode("utf-8")
        tag = hmac.new(mac_key, kid.encode("utf-8") + b"|" + nonce + b"|" + ct + b"|" + aad, hashlib.sha256).digest()
        return ":".join(
            [
                self.PREFIX,
                kid,
                base64.urlsafe_b64encode(nonce).decode("ascii"),
                base64.urlsafe_b64encode(ct).decode("ascii"),
                base64.urlsafe_b64encode(tag).decode("ascii"),
            ]
        )

    def is_encrypted(self, value: object) -> bool:
        return isinstance(value, str) and value.startswith(f"{self.PREFIX}:")

    def decrypt(self, envelope: str, *, associated_data: str = "") -> str:
        parts = envelope.split(":")
        if len(parts) != 6 or f"{parts[0]}:{parts[1]}" != self.PREFIX:
            raise DecryptionError("Malformed encrypted field envelope")
        _, _, kid, nonce_b64, ct_b64, tag_b64 = parts
        master = self.key_ring.get(kid)
        enc_key = _derive_subkey(master, b"edi-field-enc-v1")
        mac_key = _derive_subkey(master, b"edi-field-mac-v1")

        try:
            nonce = base64.urlsafe_b64decode(nonce_b64.encode("ascii"))
            ct = base64.urlsafe_b64decode(ct_b64.encode("ascii"))
            tag = base64.urlsafe_b64decode(tag_b64.encode("ascii"))
        except Exception as exc:
            raise DecryptionError("Invalid base64 encoding inside encrypted field") from exc

        aad = associated_data.encode("utf-8")
        expected = hmac.new(mac_key, kid.encode("utf-8") + b"|" + nonce + b"|" + ct + b"|" + aad, hashlib.sha256).digest()
        if not hmac.compare_digest(expected, tag):
            raise DecryptionError("Field authentication tag mismatch (possible tampering)")

        stream = _keystream(enc_key, nonce, len(ct))
        raw = bytes(a ^ b for a, b in zip(ct, stream))
        return raw.decode("utf-8")

    def reencrypt(self, envelope: str, *, associated_data: str = "") -> str:
        """Decrypt using the original key id and re-encrypt with the active key."""
        return self.encrypt(self.decrypt(envelope, associated_data=associated_data), associated_data=associated_data)


class RedactionAction(str, Enum):
    MASK = "mask"
    HASH = "hash"
    DROP = "drop"
    ENCRYPT = "encrypt"
    KEEP = "keep"


@dataclass(frozen=True)
class FieldPolicy:
    """Action to apply to a named field unless the caller holds a bypass role."""

    field_name: str
    action: RedactionAction
    bypass_roles: frozenset[str] = frozenset({"compliance_officer", "tenant_admin"})
    visible_suffix: int = 4


_TEXT_REDACTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("PHONE", re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")),
    ("SECRET", re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b")),
)


class RedactionEngine:
    """Applies field-level encryption, masking, hashing, and free-text PII scrubbing."""

    def __init__(
        self,
        cipher: FieldCipher | None = None,
        field_policies: Sequence[FieldPolicy] | None = None,
    ) -> None:
        self.cipher = cipher
        self._policies: dict[str, FieldPolicy] = {p.field_name.lower(): p for p in (field_policies or ())}

    def register_policy(self, policy: FieldPolicy) -> None:
        self._policies[policy.field_name.lower()] = policy

    @staticmethod
    def mask_value(value: str, visible_suffix: int = 4) -> str:
        if len(value) <= visible_suffix:
            return "*" * len(value)
        return "*" * (len(value) - visible_suffix) + value[-visible_suffix:]

    @staticmethod
    def hash_value(value: str) -> str:
        return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]

    def redact_text(self, text: str) -> tuple[str, int]:
        """Scrub common PII/secret patterns from free-form text, returning ``(text, hits)``."""
        hits = 0
        out = text
        for label, pattern in _TEXT_REDACTION_PATTERNS:
            out, count = pattern.subn(f"[REDACTED_{label}]", out)
            hits += count
        return out, hits

    def apply(
        self,
        record: Mapping[str, object],
        *,
        viewer_roles: frozenset[str] = frozenset(),
        associated_data: str = "",
    ) -> dict[str, object]:
        """Recursively apply field policies to a nested dictionary record."""
        result: dict[str, object] = {}
        for key, value in record.items():
            policy = self._policies.get(key.lower())
            if policy is not None and not (viewer_roles & policy.bypass_roles):
                if policy.action == RedactionAction.DROP:
                    continue
                if policy.action == RedactionAction.MASK:
                    result[key] = self.mask_value(str(value), policy.visible_suffix)
                    continue
                if policy.action == RedactionAction.HASH:
                    result[key] = self.hash_value(str(value))
                    continue
                if policy.action == RedactionAction.ENCRYPT:
                    if self.cipher is None:
                        raise ValueError("FieldCipher required for ENCRYPT redaction action")
                    if self.cipher.is_encrypted(value):
                        result[key] = value
                    else:
                        result[key] = self.cipher.encrypt(str(value), associated_data=f"{associated_data}:{key}")
                    continue

            if isinstance(value, Mapping):
                result[key] = self.apply(value, viewer_roles=viewer_roles, associated_data=f"{associated_data}:{key}")
            elif isinstance(value, list):
                result[key] = [
                    self.apply(item, viewer_roles=viewer_roles, associated_data=f"{associated_data}:{key}")
                    if isinstance(item, Mapping)
                    else item
                    for item in value
                ]
            else:
                result[key] = value
        return result
