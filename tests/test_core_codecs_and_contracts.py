"""Unit tests for SPEC-000 global codecs, deterministic primary keys, crypto, and JCS."""

from __future__ import annotations

import pytest

from kanonrag.core.codecs import (
    ZERO_LSN_HEX,
    CompositeLSN,
    compute_bucket_id,
    compute_cdc_partition,
    compute_cert_no_hmac,
    compute_request_sha256,
    decode_lsn_hex,
    decrypt_cert_no,
    encode_lsn_hex,
    encrypt_cert_no,
    make_chunk_id,
    make_community_id,
    make_entity_id,
    make_fact_id,
    mask_cert_no,
    normalize_cert_no,
    scrub_sensitive_text,
)


def test_lsn_hex_spec_vector_and_lexicographical_ordering() -> None:
    # Exact test vector from SPEC-000 §3.1: ver_tli=1, ver_lsn=0/16B3748 (23803720), ver_seq=12
    encoded = encode_lsn_hex(1, "0/16B3748", 12)
    assert encoded == "000100000000016B37480000C"
    assert len(encoded) == 25

    decoded = decode_lsn_hex(encoded)
    assert decoded == CompositeLSN(ver_tli=1, ver_lsn_int=23803720, ver_seq=12)
    assert decoded.pg_lsn == "0/16B3748"
    assert CompositeLSN.zero().lsn_hex == ZERO_LSN_HEX

    a = CompositeLSN.from_parts(1, "0/16B3748", 3)
    b = CompositeLSN.from_parts(1, "0/16B3748", 15)
    c = CompositeLSN.from_parts(1, "1/0000001", 0)
    d = CompositeLSN.from_parts(2, "0/0000001", 0)
    assert a < b < c < d
    assert a.lsn_hex < b.lsn_hex < c.lsn_hex < d.lsn_hex

    with pytest.raises(ValueError):
        decode_lsn_hex("000100000000016b37480000c")  # lowercase rejected


def test_cert_normalization_hmac_encryption_and_masking() -> None:
    hmac_key = b"k" * 32
    aes_key = b"a" * 32

    # Full-width characters, spaces, and hyphens normalize to identical representation
    raw_a = " ９１３１０１００-ma1x 123456 "
    raw_b = "91310100MA1X123456"
    assert normalize_cert_no(raw_a) == raw_b
    assert compute_cert_no_hmac(raw_a, hmac_key) == compute_cert_no_hmac(raw_b, hmac_key)
    assert len(compute_cert_no_hmac(raw_a, hmac_key)) == 64

    blob = encrypt_cert_no(raw_a, aes_key, key_version=3)
    assert blob[0] == 3
    ver, plain = decrypt_cert_no(blob, aes_key)
    assert ver == 3
    assert plain == raw_b

    # 18-char rule: first 6 + 8 '*' + last 4
    assert mask_cert_no("91310100123456MA1X") == "913101********MA1X"
    # >= 8 non-18 rule: first 3 + '*' * (L - 6) + last 3
    assert mask_cert_no("HK12345678") == "HK1****678"
    # < 8 rule: first 1 + '****' + last 1
    assert mask_cert_no("AB1234") == "A****4"

    scrubbed = scrub_sensitive_text("核查周明远身份证31010419780512291X及统一代码913100001234564821记录")
    assert "31010419780512291X" not in scrubbed
    assert "913100001234564821" not in scrubbed
    assert "310104********291X" in scrubbed
    assert "913100********4821" in scrubbed


def test_deterministic_primary_keys_jcs_and_bucketing() -> None:
    ent_v = make_entity_id("Company", cert_no_hmac="f" * 64)
    assert ent_v.startswith("ent_") and len(ent_v) == 36

    ent_prov = make_entity_id("Person")
    assert ent_prov.startswith("ent_prov_") and len(ent_prov) == 41

    ent_doc = make_entity_id("PolicyDoc", doc_id="doc_001")
    assert ent_doc.startswith("ent_doc_") and len(ent_doc) == 40

    ent_cls = make_entity_id("Clause", doc_id="doc_001", section_path="第一章 > 第一条")
    assert ent_cls.startswith("ent_cls_") and len(ent_cls) == 40

    # SYMMETRIC_EXCLUSIVE swaps endpoints so (B, A) and (A, B) yield identical 44-char fact_id
    fid1 = make_fact_id("ent_z", "KINSHIP_WITH", "配偶", "ent_a", "", "2024-01-01", "SYMMETRIC_EXCLUSIVE")
    fid2 = make_fact_id("ent_a", "KINSHIP_WITH", "配偶", "ent_z", "", "2024-01-01", "SYMMETRIC_EXCLUSIVE")
    assert fid1 == fid2 and len(fid1) == 44

    cid = make_chunk_id("doc_001", "CLAUSE_BODY", "第一章 > 第一条", 0)
    assert cid.startswith("chk_") and len(cid) == 40

    comm_id = make_community_id("POLICY", 2, ["ent_2", "ent_1"])
    assert comm_id == make_community_id("POLICY", 2, ["ent_1", "ent_2"])
    assert comm_id.startswith("comm_policy_l2_")

    # RFC 8785 JCS canonicalization is invariant to dict insertion order
    h1 = compute_request_sha256({"b": [1, 2.0], "a": {"z": True, "y": None}})
    h2 = compute_request_sha256({"a": {"y": None, "z": True}, "b": [1, 2]})
    assert h1 == h2 and len(h1) == 64

    b_id = compute_bucket_id(fid1)
    assert 0 <= b_id <= 255
    part_id = compute_cdc_partition("ent_8f14e45fceea167a5a36dedd4bea2543", 64)
    assert 0 <= part_id <= 63
