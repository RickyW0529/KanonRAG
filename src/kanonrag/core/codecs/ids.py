"""Deterministic primary keys, RFC 8785 JCS SHA-256, 256-bucket MD5 & Murmur2 routing (SPEC-000 §3.2)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import unicodedata
from collections.abc import Iterable, Mapping
from datetime import date
from typing import Any

INTERNAL_ENTITY_ALIAS_PREFIXES: tuple[str, ...] = (
    "DOC_ID:",
    "CLAUSE:",
    "CHUNK_ID:",
    "UNINDEXED_POL:",
    "OWNER_ORG:",
)

_SAFE_S3_KEY_RE = re.compile(r"^[A-Za-z0-9_.\-/]+$")
_PURE_DIGITS_RE = re.compile(r"^[0-9]+$")
_UPPER_ALNUM_RE = re.compile(r"^[A-Z][A-Z0-9]*$")
_LOWER_HEX8_RE = re.compile(r"^[0-9a-f]{8}$")


def has_internal_alias_prefix(
    s: str,
    prefixes: tuple[str, ...] = INTERNAL_ENTITY_ALIAS_PREFIXES,
) -> bool:
    """Return True if NFKC-normalized, stripped, uppercased `s` starts with any reserved internal alias prefix."""
    if not isinstance(s, str):
        return False
    return unicodedata.normalize("NFKC", s).strip().upper().startswith(prefixes)


def is_own_ext_or_prov_doc_id(doc_id: str, org_code: str | None) -> bool:
    """Return True iff `ext_...` / `prov_...` `doc_id` belongs to `org_code` and not to a numeric or uppercase sub-org."""
    if not org_code or not isinstance(doc_id, str):
        return False
    for pfx in (f"ext_{org_code}_", f"prov_{org_code}_"):
        if doc_id.startswith(pfx):
            rest = doc_id[len(pfx) :]
            if not rest:
                return False
            if "_" in rest:
                seg1, after = rest.split("_", 1)
                if _PURE_DIGITS_RE.fullmatch(seg1):
                    return False
                if _UPPER_ALNUM_RE.fullmatch(seg1) and not _PURE_DIGITS_RE.fullmatch(after):
                    return False
            return True
    return False


def extract_ext_or_prov_doc_owner_org(doc_id: str) -> str | None:
    """Extract the primary owner `org_code` from an `ext_<ORG>_...` or `prov_<ORG>_...` `doc_id`, or None."""
    if not isinstance(doc_id, str):
        return None
    for pfx in ("ext_", "prov_"):
        if doc_id.startswith(pfx):
            body = doc_id[len(pfx) :]
            parts = body.split("_")
            if len(parts) < 2 or not _UPPER_ALNUM_RE.fullmatch(parts[0]):
                return None
            probe_doc_id = doc_id
            if (
                len(parts) >= 3
                and _LOWER_HEX8_RE.fullmatch(parts[-1])
                and any(ch in "abcdef" for ch in parts[-1])
                and (len(parts) >= 4 or any(ch.isdigit() for ch in parts[-2]))
            ):
                probe_doc_id = f"{pfx}{'_'.join(parts[:-1])}_00000000"
            for k in range(1, len(parts)):
                seg = parts[k - 1]
                if k > 1 and not (
                    _UPPER_ALNUM_RE.fullmatch(seg) or _PURE_DIGITS_RE.fullmatch(seg)
                ):
                    break
                cand_org = "_".join(parts[:k])
                if is_own_ext_or_prov_doc_id(probe_doc_id, cand_org):
                    return cand_org
            return None
    return None


def parse_and_validate_s3_uri(
    uri: str,
    allowed_buckets: tuple[str, ...] = ("kb-raw-docs",),
) -> tuple[str, str]:
    """Validate strict `s3://<bucket>/<key>` URI against bucket whitelist and LFI/SSRF traversal."""
    if not isinstance(uri, str) or not uri.startswith("s3://"):
        raise ValueError(f"URI must start with s3://; got {uri!r}")
    remainder = uri[5:]
    bucket, sep, key = remainder.partition("/")
    if sep != "/" or bucket not in allowed_buckets:
        raise ValueError(
            f"URI bucket {bucket!r} is not in allowed buckets {allowed_buckets!r}"
        )
    if (
        not key
        or len(key) > 1024
        or key.startswith("/")
        or key.endswith("/")
        or "://" in key
        or "\\" in key
        or "?" in key
        or "#" in key
        or not _SAFE_S3_KEY_RE.match(key)
    ):
        raise ValueError(f"Unsafe or malformed S3 object key in URI {uri!r}")
    segments = key.split("/")
    if any(seg in ("", ".", "..") for seg in segments):
        raise ValueError(f"Path traversal or empty segment forbidden in S3 URI {uri!r}")
    return bucket, key


def uuid7_hex(now_ms: int | None = None) -> str:
    """Generate RFC 9562 UUIDv7 as a 32-character lowercase hex string."""
    ts_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    ts_ms &= (1 << 48) - 1
    rand_bytes = os.urandom(10)
    rand_a = int.from_bytes(rand_bytes[:2], "big") & 0x0FFF
    rand_b = int.from_bytes(rand_bytes[2:], "big") & ((1 << 62) - 1)

    hi_64 = (ts_ms << 16) | (0x7 << 12) | rand_a
    lo_64 = (0b10 << 62) | rand_b
    return f"{hi_64:016x}{lo_64:016x}"


def make_trace_id() -> str:
    return f"trc_{uuid7_hex()}"


def make_entity_id(
    entity_type: str,
    *,
    cert_no_hmac: str | None = None,
    doc_id: str | None = None,
    section_path: str | None = None,
) -> str:
    """Compute deterministic entity_id (or UUIDv7 provisional ID) per SPEC-000 §3.2."""
    if entity_type in ("Company", "Person"):
        if cert_no_hmac:
            raw = f"{entity_type}|{cert_no_hmac}".encode()
            return "ent_" + hashlib.sha256(raw).hexdigest()[:32]
        return "ent_prov_" + uuid7_hex()
    if entity_type == "PolicyDoc":
        if not doc_id:
            raise ValueError("doc_id is required for PolicyDoc entity_id")
        raw = f"PolicyDoc|{doc_id}".encode()
        return "ent_doc_" + hashlib.sha256(raw).hexdigest()[:32]
    if entity_type == "Clause":
        if not doc_id or section_path is None:
            raise ValueError("doc_id and section_path are required for Clause entity_id")
        raw = f"Clause|{doc_id}|{section_path}".encode()
        return "ent_cls_" + hashlib.sha256(raw).hexdigest()[:32]
    raise ValueError(f"Unsupported entity_type: {entity_type!r}")


def make_fact_id(
    subj_entity_id: str,
    rel_type: str,
    rel_sub_type: str,
    obj_entity_id: str,
    external_biz_key: str,
    valid_from: date | str,
    exclusivity_mode: str = "NONE",
) -> str:
    """Compute 44-char deterministic fact_id with SYMMETRIC_EXCLUSIVE endpoint canonicalization."""
    s_id, o_id = subj_entity_id, obj_entity_id
    if exclusivity_mode == "SYMMETRIC_EXCLUSIVE" and s_id > o_id:
        s_id, o_id = o_id, s_id
    vf = valid_from.isoformat() if isinstance(valid_from, date) else str(valid_from)
    raw = f"{s_id}|{rel_type}|{rel_sub_type or ''}|{o_id}|{external_biz_key or ''}|{vf}"
    return "fct_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:40]


def make_chunk_id(
    doc_id: str,
    chunk_type: str,
    section_path: str,
    chunk_seq_no: int,
) -> str:
    """Compute 40-char deterministic chunk_id per SPEC-000 §3.2."""
    raw = f"{doc_id}|{chunk_type}|{section_path}|{chunk_seq_no}"
    return "chk_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:36]


def extract_policy_doc_ids(aliases: Iterable[str]) -> list[str]:
    """Extract unique backing `doc_id` tokens from `DOC_ID:<did>` and `CLAUSE:<did>:...` aliases."""
    out: list[str] = []
    seen: set[str] = set()
    for al in aliases:
        if not isinstance(al, str):
            continue
        did = ""
        if al.startswith("DOC_ID:"):
            did = al.split(":", 1)[1]
        elif al.startswith("CLAUSE:"):
            parts = al.split(":", 2)
            if len(parts) >= 2:
                did = parts[1]
        if did and did not in seen:
            seen.add(did)
            out.append(did)
    return out


def normalize_policy_doc_id_aliases(aliases: Iterable[str]) -> list[str]:
    """Ensure every `CLAUSE:<did>:...` alias is accompanied by `DOC_ID:<did>` for GIN index lookup."""
    out: list[str] = []
    seen: set[str] = set()
    clause_dids: list[str] = []
    for al in aliases:
        if not isinstance(al, str):
            continue
        if al not in seen:
            seen.add(al)
            out.append(al)
        if al.startswith("CLAUSE:"):
            parts = al.split(":", 2)
            if len(parts) >= 2 and parts[1]:
                clause_dids.append(parts[1])
    for did in reversed(clause_dids):
        doc_tag = f"DOC_ID:{did}"
        if doc_tag not in seen:
            seen.add(doc_tag)
            out.insert(0, doc_tag)
    return out


def make_unindexed_policy_marker(
    entity_id: str,
    visibility_triplet: tuple[str, list[str], list[str]] | None = None,
    migrated_fact_ids: Iterable[str] | None = None,
) -> str:
    """Build internal merge-lineage alias preserving an unindexed policy's ACL & surviving fact IDs across MERGE/SPLIT."""
    if visibility_triplet is None:
        return f"UNINDEXED_POL:{entity_id}"
    tier, orgs, roles = visibility_triplet
    orgs_s = ",".join(sorted({o for o in orgs if o}))
    roles_s = ",".join(sorted({r for r in roles if r}))
    if migrated_fact_ids is not None:
        fids = sorted({fid for fid in migrated_fact_ids if fid})
        fids_s = ",".join(fids)
        return f"UNINDEXED_POL:{entity_id}|{tier}|{orgs_s}|{roles_s}|{fids_s}"
    return f"UNINDEXED_POL:{entity_id}|{tier}|{orgs_s}|{roles_s}"


def make_entity_owner_org_marker(org_code: str) -> str:
    """Build exact-delimiter internal creator/owner org alias (`OWNER_ORG:<org_code>`)."""
    return f"OWNER_ORG:{org_code.strip()}"


def extract_entity_owner_orgs(aliases: Iterable[str]) -> list[str]:
    """Extract exact owner `org_code` tokens from `OWNER_ORG:<org_code>` internal aliases."""
    out: list[str] = []
    seen: set[str] = set()
    for al in aliases:
        if not isinstance(al, str) or not al.startswith("OWNER_ORG:"):
            continue
        org = al.split(":", 1)[1].strip()
        if org and org not in seen:
            seen.add(org)
            out.append(org)
    return out


def extract_marker_fact_ids(aliases: Iterable[str]) -> list[str]:
    """Extract unique migrated/tracked `fact_id` tokens across all `UNINDEXED_POL:...` lineage markers."""
    out: list[str] = []
    seen: set[str] = set()
    for _, _, m_fids in parse_unindexed_policy_marker_specs(aliases):
        if m_fids:
            for fid in m_fids:
                if fid and fid not in seen:
                    seen.add(fid)
                    out.append(fid)
    return out


def parse_unindexed_policy_marker_specs(
    aliases: Iterable[str],
) -> list[tuple[str, tuple[str, list[str], list[str]] | None, list[str] | None]]:
    """Parse `(entity_id, optional_visibility_triplet, optional_migrated_fact_ids)` from `UNINDEXED_POL:...` aliases."""
    out: list[tuple[str, tuple[str, list[str], list[str]] | None, list[str] | None]] = []
    seen: set[str] = set()
    for al in aliases:
        if not isinstance(al, str) or not al.startswith("UNINDEXED_POL:"):
            continue
        body = al.split(":", 1)[1]
        if not body or body in seen:
            continue
        seen.add(body)
        if "|" in body:
            parts = body.split("|", 4)
            if len(parts) in (4, 5) and parts[0] and parts[1]:
                orgs = [o for o in parts[2].split(",") if o]
                roles = [r for r in parts[3].split(",") if r]
                fids = (
                    [f for f in parts[4].split(",") if f]
                    if len(parts) == 5
                    else None
                )
                out.append((parts[0], (parts[1], orgs, roles), fids))
                continue
        out.append((body, None, None))
    return out


def parse_unindexed_policy_markers(
    aliases: Iterable[str],
) -> list[tuple[str, tuple[str, list[str], list[str]] | None]]:
    """Parse `(entity_id, optional_visibility_triplet)` from `UNINDEXED_POL:...` aliases."""
    return [(eid, tr) for eid, tr, _ in parse_unindexed_policy_marker_specs(aliases)]


def extract_unindexed_policy_markers(aliases: Iterable[str]) -> list[str]:
    """Extract absorbed unindexed policy entity IDs from `UNINDEXED_POL:...` aliases."""
    out: list[str] = []
    seen: set[str] = set()
    for eid, _ in parse_unindexed_policy_markers(aliases):
        if eid not in seen:
            seen.add(eid)
            out.append(eid)
    return out


def has_unindexed_policy_lineage(
    entity_type: str,
    aliases: Iterable[str],
    docs_map: Mapping[str, Any],
) -> bool:
    """Return True when a `PolicyDoc`/`Clause` lacks full `kb_documents` backing or carries merged unindexed policy lineage."""
    if entity_type not in ("PolicyDoc", "Clause"):
        return False
    alias_list = list(aliases)
    if extract_unindexed_policy_markers(alias_list):
        return True
    dids = extract_policy_doc_ids(alias_list)
    if not dids:
        return True
    return any(did not in docs_map for did in dids)


def make_community_id(
    doc_category: str,
    community_level: int,
    core_entity_ids: list[str] | tuple[str, ...],
) -> str:
    """Compute deterministic community_id per SPEC-000 §3.2."""
    joined = ",".join(sorted(set(core_entity_ids)))
    digest = hashlib.sha256(joined.encode("utf-8")).hexdigest()[:24]
    return f"comm_{doc_category.lower()}_l{community_level}_{digest}"


def _jcs_format_float(val: float) -> str:
    """Format IEEE-754 binary64 float per RFC 8785 §3.2.2.3 (ECMAScript Number::toString)."""
    if not math.isfinite(val):
        raise ValueError("RFC 8785 JCS forbids NaN or Infinity")
    if val == 0.0:
        return "0"
    sign = "-" if val < 0.0 else ""
    mant, _, exp_part = repr(abs(val)).lower().partition("e")
    exp = int(exp_part) if exp_part else 0
    if "." in mant:
        int_part, frac_part = mant.split(".")
        raw_digits = int_part + frac_part
        dec_exp = exp - len(frac_part)
    else:
        raw_digits = mant
        dec_exp = exp
    stripped_leading = raw_digits.lstrip("0")
    digits = stripped_leading.rstrip("0")
    dec_exp += len(stripped_leading) - len(digits)
    k = len(digits)
    n = dec_exp + k
    if k <= n <= 21:
        body = digits + ("0" * (n - k))
    elif 0 < n <= 21:
        body = f"{digits[:n]}.{digits[n:]}"
    elif -6 < n <= 0:
        body = f"0.{'0' * (-n)}{digits}"
    else:
        sci_exp = n - 1
        exp_sign = "+" if sci_exp > 0 else "-"
        mant_str = digits if k == 1 else f"{digits[0]}.{digits[1:]}"
        body = f"{mant_str}e{exp_sign}{abs(sci_exp)}"
    return f"{sign}{body}"


def _jcs_format_value(val: Any) -> str:
    if val is None:
        return "null"
    if val is True:
        return "true"
    if val is False:
        return "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return _jcs_format_float(val)
    if isinstance(val, str):
        return json.dumps(val, ensure_ascii=False)
    if isinstance(val, (list, tuple)):
        return "[" + ",".join(_jcs_format_value(item) for item in val) + "]"
    if isinstance(val, dict):
        # Sort keys lexicographically by UTF-16 code units per RFC 8785 §3.2.3
        sorted_items = sorted(val.items(), key=lambda kv: str(kv[0]).encode("utf-16-be"))
        parts = [f"{json.dumps(str(k), ensure_ascii=False)}:{_jcs_format_value(v)}" for k, v in sorted_items]
        return "{" + ",".join(parts) + "}"
    raise TypeError(f"Unsupported type for RFC 8785 JCS serialization: {type(val)!r}")


def jcs_canonicalize(obj: Any) -> str:
    """Serialize JSON value according to RFC 8785 (JSON Canonicalization Scheme)."""
    return _jcs_format_value(obj)


def compute_request_sha256(payload_obj: Any) -> str:
    """Compute 64-char lowercase SHA-256 digest of RFC 8785 canonical JSON."""
    canonical = jcs_canonicalize(payload_obj)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_bucket_id(pk: str) -> int:
    """Compute deterministic 256-bucket index: first unsigned byte of MD5(utf8(pk))."""
    return hashlib.md5(pk.encode("utf-8")).digest()[0]


def murmur2_unsigned(data: bytes, seed: int = 0x9747B28C) -> int:
    """Kafka-compatible 32-bit Murmur2 positive hash (Utils.toPositive(Utils.murmur2(bytes)))."""
    m = 0x5BD1E995
    r = 24
    length = len(data)
    h = (seed ^ length) & 0xFFFFFFFF

    length4 = length // 4
    for i in range(length4):
        i4 = i * 4
        k = (
            (data[i4] & 0xFF)
            | ((data[i4 + 1] & 0xFF) << 8)
            | ((data[i4 + 2] & 0xFF) << 16)
            | ((data[i4 + 3] & 0xFF) << 24)
        )
        k = (k * m) & 0xFFFFFFFF
        k ^= k >> r
        k = (k * m) & 0xFFFFFFFF
        h = (h * m) & 0xFFFFFFFF
        h ^= k

    rem = length % 4
    tail_idx = length4 * 4
    if rem == 3:
        h ^= (data[tail_idx + 2] & 0xFF) << 16
    if rem >= 2:
        h ^= (data[tail_idx + 1] & 0xFF) << 8
    if rem >= 1:
        h ^= data[tail_idx] & 0xFF
        h = (h * m) & 0xFFFFFFFF

    h ^= h >> 13
    h = (h * m) & 0xFFFFFFFF
    h ^= h >> 15
    return h & 0x7FFFFFFF


def compute_cdc_partition(routing_key: str, num_partitions: int = 64) -> int:
    """Map routing_key to fixed partition [0 .. num_partitions - 1] per SPEC-005 §3.2."""
    return murmur2_unsigned(routing_key.encode("utf-8")) % num_partitions
