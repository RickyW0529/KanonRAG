"""Certificate normalization, HMAC-SHA256 indexing, AES-256-GCM encryption & masking (SPEC-000 §3.2)."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import unicodedata

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

_INTERNAL_STRIP_RE = re.compile(r"[\s\u3000\-]+")
# 18-char Unified Social Credit Code (case-insensitive) or PRC Resident ID pattern for audit log scrubbing
_SENSITIVE_CERT_IN_TEXT_RE = re.compile(
    r"(?<![A-Za-z0-9])([0-9A-HJ-NPQRTUWXYa-hj-npqrtuwxy]{2}\d{6}[0-9A-HJ-NPQRTUWXYa-hj-npqrtuwxy]{10}|\d{17}[\dXx])(?![A-Za-z0-9])"
)


def normalize_cert_no(cert_no: str) -> str:
    """NFKC normalize, strip all whitespace & hyphens, and uppercase ASCII letters."""
    nfkc = unicodedata.normalize("NFKC", cert_no).strip()
    cleaned = _INTERNAL_STRIP_RE.sub("", nfkc).upper()
    if not cleaned:
        raise ValueError("Certificate number is empty after normalization")
    return cleaned


def compute_cert_no_hmac(cert_no: str, hmac_key: bytes) -> str:
    """Compute 64-char lowercase HMAC-SHA256 hex digest over normalized certificate number."""
    norm = normalize_cert_no(cert_no)
    return hmac.new(hmac_key, norm.encode("utf-8"), hashlib.sha256).hexdigest()


def encrypt_cert_no(cert_no: str, aes_key: bytes, key_version: int = 1) -> bytes:
    """Encrypt normalized cert_no into: 1B key_version || 12B nonce || ciphertext || 16B GCM tag."""
    if not (1 <= key_version <= 255):
        raise ValueError("key_version must fit in 1 unsigned byte (1..255)")
    norm = normalize_cert_no(cert_no)
    nonce = os.urandom(12)
    aesgcm = AESGCM(aes_key)
    ct_and_tag = aesgcm.encrypt(nonce, norm.encode("utf-8"), None)
    return bytes([key_version]) + nonce + ct_and_tag


def decrypt_cert_no(cipher_blob: bytes, aes_key: bytes) -> tuple[int, str]:
    """Decrypt cert_no_cipher (offline governance/compliance tool only; never invoked on query path)."""
    if len(cipher_blob) < 1 + 12 + 16:
        raise ValueError("Malformed cert_no_cipher blob")
    key_version = cipher_blob[0]
    nonce = cipher_blob[1:13]
    ct_and_tag = cipher_blob[13:]
    plaintext = AESGCM(aes_key).decrypt(nonce, ct_and_tag, None).decode("utf-8")
    return key_version, plaintext


def mask_cert_no(cert_no: str) -> str:
    """Generate deterministic masked certificate display string per SPEC-000 §3.2."""
    norm = normalize_cert_no(cert_no)
    length = len(norm)
    if length == 18:
        return f"{norm[:6]}********{norm[-4:]}"
    if length >= 8:
        return f"{norm[:3]}{'*' * (length - 6)}{norm[-3:]}"
    if length >= 2:
        return f"{norm[0]}****{norm[-1]}"
    return "****"


def scrub_sensitive_text(text: str) -> str:
    """Mask 18-char ID card / Unified Social Credit Code substrings inside free-form query text."""
    return _SENSITIVE_CERT_IN_TEXT_RE.sub(lambda m: mask_cert_no(m.group(0)), text)


def sign_governance_override_token(batch_source: str, secret: str) -> str:
    """Sign an administrative circuit-breaker override token for a specific batch_source."""
    sig = hmac.new(secret.encode("utf-8"), batch_source.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"gov1.{batch_source}.{sig}"


def verify_governance_override_token(token: str | None, batch_source: str, secret: str) -> bool:
    if not token:
        return False
    expected = sign_governance_override_token(batch_source=batch_source, secret=secret)
    return hmac.compare_digest(token.strip(), expected)
