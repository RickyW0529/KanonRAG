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
_CERT_SEP_ONLY_RE = re.compile(r"^[\s\u3000\-—–－]{1,3}$")
_HYPHEN_ONLY_RE = re.compile(r"^[\-—–－]+$")
_ALNUM_RUN_RE = re.compile(r"[0-9A-Za-z\uff10-\uff19\uff21-\uff3a\uff41-\uff5a]+")
# Exact normalized 18-char Unified Social Credit Code or PRC Resident ID
_EXACT_18_CERT_RE = re.compile(
    r"^([0-9A-HJ-NPQRTUWXY]{2}\d{6}[0-9A-HJ-NPQRTUWXY]{10}|\d{17}[\dX])$"
)
_STRICT_PRC_ID_18_RE = re.compile(
    r"^\d{6}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dX]$"
)
# GB 32100-2015: pos 1 dept code in [159ANY], pos 2 org category code is strictly digit [1-9]
_STRICT_USCC_18_RE = re.compile(
    r"^[159ANY][1-9]\d{6}[0-9A-HJ-NPQRTUWXY]{10}$"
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


def _cert_candidate_quality(norm: str, ws_seps: int, *, strict_only: bool = False) -> int:
    """Return >0 quality score when `norm` is a valid 18-char cert; higher prefers canonical ID/USCC."""
    if len(norm) != 18 or not _EXACT_18_CERT_RE.match(norm):
        return 0
    if _STRICT_PRC_ID_18_RE.match(norm):
        return 32 - min(ws_seps, 9)
    if _STRICT_USCC_18_RE.match(norm):
        return 30 - min(ws_seps, 9)
    if strict_only:
        return 0
    return 10 - min(ws_seps, 9)


def scrub_sensitive_text(text: str) -> str:
    """Mask 18-char ID card / Unified Social Credit Code substrings (including spaces/hyphens/full-width/letter prefixes)."""
    if not text:
        return text
    runs: list[tuple[int, int, str]] = [
        (m.start(), m.end(), unicodedata.normalize("NFKC", m.group(0)).upper())
        for m in _ALNUM_RUN_RE.finditer(text)
    ]
    if not runs:
        return text

    n = len(runs)

    def _window_at(start_idx: int, prefix_len: int = 0) -> tuple[int, str, int, int] | None:
        # Do not start mid-hyphenated-token (e.g. second piece of `2026-12-04`), unless separated by an alpha prefix (`Order-ID310104...`)
        if prefix_len == 0 and start_idx > 0:
            prev_sep = text[runs[start_idx - 1][1] : runs[start_idx][0]]
            if _HYPHEN_ONLY_RE.match(prev_sep):
                return None
        first_norm = runs[start_idx][2]
        if prefix_len < 0 or prefix_len >= len(first_norm):
            return None
        if prefix_len > 0 and not all("A" <= ch <= "Z" for ch in first_norm[:prefix_len]):
            return None

        acc = first_norm[prefix_len:]
        ws_count = 0
        for j in range(start_idx, n):
            if j > start_idx:
                sep = text[runs[j - 1][1] : runs[j][0]]
                if not _CERT_SEP_ONLY_RE.match(sep):
                    return None
                if any(ch.isspace() or ch == "\u3000" for ch in sep):
                    ws_count += 1
                acc += runs[j][2]
            if len(acc) >= 18:
                if len(acc) != 18:
                    return None
                # Do not slice mid-hyphenated-token (e.g. `1101011990` before `-0307-123X`)
                if j + 1 < n:
                    next_sep = text[runs[j][1] : runs[j + 1][0]]
                    if _HYPHEN_ONLY_RE.match(next_sep):
                        return None
                qual = _cert_candidate_quality(acc, ws_count, strict_only=(prefix_len > 0))
                return (j, acc, qual, prefix_len) if qual > 0 else None
        return None

    def _best_window_from(start_idx: int) -> tuple[int, str, int, int] | None:
        first_norm = runs[start_idx][2]
        max_alpha = 0
        while max_alpha < len(first_norm) and "A" <= first_norm[max_alpha] <= "Z":
            max_alpha += 1
        best: tuple[int, str, int, int] | None = None
        for plen in range(min(max_alpha, len(first_norm) - 1) + 1):
            cand = _window_at(start_idx, plen)
            if cand is not None and (
                best is None or (cand[2], -cand[3]) > (best[2], -best[3])
            ):
                best = cand
        return best

    out_parts: list[str] = []
    cursor_char = 0
    i = 0
    while i < n:
        cand = _best_window_from(i)
        if cand is None:
            i += 1
            continue
        end_j, norm_cert, qual, plen = cand
        # If this window crossed whitespace/runs, check whether an overlapping later run
        # forms a higher-quality canonical PRC ID / USCC (preventing preceding 8-digit dates from stealing prefix)
        prefer_later = False
        for k in range(i + 1, end_j + 1):
            later = _best_window_from(k)
            if later is not None and later[0] > end_j and later[2] > qual:
                prefer_later = True
                break
        if prefer_later:
            i += 1
            continue

        span_start = runs[i][0] + plen
        span_end = runs[end_j][1]
        out_parts.append(text[cursor_char:span_start])
        out_parts.append(mask_cert_no(norm_cert))
        cursor_char = span_end
        i = end_j + 1

    if cursor_char == 0:
        return text
    out_parts.append(text[cursor_char:])
    return "".join(out_parts)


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
