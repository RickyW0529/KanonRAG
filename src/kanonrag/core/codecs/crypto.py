"""Certificate normalization, HMAC-SHA256 indexing, AES-256-GCM encryption & masking (SPEC-000 §3.2)."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import time
import unicodedata

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

_INTERNAL_STRIP_RE = re.compile(r"[\s\u3000\-—–－]+")
# Exact normalized 18-char Unified Social Credit Code or PRC Resident ID
_EXACT_18_CERT_RE = re.compile(
    r"^([0-9A-HJ-NPQRTUWXY]{2}\d{6}[0-9A-HJ-NPQRTUWXY]{10}|\d{17}[\dX])$"
)
# Matches 18 ASCII or full-width alphanumeric chars optionally separated by spaces/hyphens
_SENSITIVE_CERT_CANDIDATE_RE = re.compile(
    r"(?<![0-9A-Za-z\uff10-\uff19\uff21-\uff3a\uff41-\uff5a])"
    r"(?:[0-9A-Za-z\uff10-\uff19\uff21-\uff3a\uff41-\uff5a][\s\u3000\-—–－]{0,3}){17}"
    r"[0-9A-Za-z\uff10-\uff19\uff21-\uff3a\uff41-\uff5a]"
    r"(?![0-9A-Za-z\uff10-\uff19\uff21-\uff3a\uff41-\uff5a])"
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
    """Mask 18-char ID card / Unified Social Credit Code substrings (including spaces/hyphens/full-width)."""
    def _replace_if_cert(match: re.Match[str]) -> str:
        raw = match.group(0)
        try:
            norm = normalize_cert_no(raw)
        except ValueError:
            return raw
        if len(norm) == 18 and _EXACT_18_CERT_RE.match(norm):
            return mask_cert_no(norm)
        return raw

    return _SENSITIVE_CERT_CANDIDATE_RE.sub(_replace_if_cert, text)


def sign_governance_override_token(
    batch_source: str,
    secret: str,
    *,
    request_sha256: str,
    expires_at_sec: int | None = None,
    ttl_seconds: int = 300,
    nonce: str | None = None,
) -> str:
    """Sign an administrative circuit-breaker override token bound to expiry, request_sha256, and nonce."""
    if not batch_source or "." in batch_source or "|" in batch_source:
        raise ValueError("Invalid batch_source for governance override token")
    req_hash = request_sha256.strip().lower()
    if not req_hash or "." in req_hash or "|" in req_hash:
        raise ValueError("request_sha256 is required for governance override token")
    exp = (int(time.time()) + int(ttl_seconds)) if expires_at_sec is None else int(expires_at_sec)
    tok_nonce = nonce if nonce is not None else os.urandom(8).hex()
    if not tok_nonce or "." in tok_nonce or "|" in tok_nonce:
        raise ValueError("Invalid nonce for governance override token")
    payload = f"gov2|{batch_source}|{exp}|{req_hash}|{tok_nonce}"
    sig = hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"gov2.{batch_source}.{exp}.{req_hash}.{tok_nonce}.{sig}"


def verify_governance_override_token(
    token: str | None,
    batch_source: str,
    secret: str,
    *,
    request_sha256: str,
    now_sec: int | None = None,
    max_ttl_seconds: int = 3600,
) -> bool:
    """Verify gov2 token signature, batch_source, request_sha256 binding, and expiration window."""
    if not token or not request_sha256:
        return False
    parts = token.strip().split(".")
    if len(parts) != 6 or parts[0] != "gov2":
        return False
    _, tok_source, exp_str, tok_req_sha, tok_nonce, tok_sig = parts
    if not tok_nonce or tok_source != batch_source:
        return False
    req_hash = request_sha256.strip().lower()
    if not hmac.compare_digest(tok_req_sha.lower(), req_hash):
        return False
    try:
        exp = int(exp_str)
    except ValueError:
        return False
    cur = int(time.time()) if now_sec is None else int(now_sec)
    if cur > exp or (exp - cur) > max_ttl_seconds:
        return False
    payload = f"gov2|{batch_source}|{exp}|{req_hash}|{tok_nonce}"
    expected_sig = hmac.new(
        secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(tok_sig, expected_sig)
