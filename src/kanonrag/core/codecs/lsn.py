"""Composite log sequence number (ver_tli, ver_lsn, ver_seq) <-> 25-char hex codec (SPEC-000 §3.1)."""

from __future__ import annotations

import re
from dataclasses import dataclass

LSN_HEX_PATTERN = re.compile(r"^[0-9A-F]{25}$")
ZERO_LSN_HEX = "0000000000000000000000000"


def pg_lsn_to_int(pg_lsn: str | int) -> int:
    """Convert PostgreSQL 'X/YYYYYYYY' LSN string or integer to unsigned 64-bit integer."""
    if isinstance(pg_lsn, int):
        if not (0 <= pg_lsn <= 0xFFFFFFFFFFFFFFFF):
            raise ValueError(f"ver_lsn out of 64-bit unsigned range: {pg_lsn}")
        return pg_lsn
    text = pg_lsn.strip()
    if "/" not in text:
        val = int(text, 10)
        if not (0 <= val <= 0xFFFFFFFFFFFFFFFF):
            raise ValueError(f"ver_lsn out of 64-bit unsigned range: {pg_lsn}")
        return val
    hi_str, lo_str = text.split("/", 1)
    hi = int(hi_str, 16)
    lo = int(lo_str, 16)
    if not (0 <= hi <= 0xFFFFFFFF and 0 <= lo <= 0xFFFFFFFF):
        raise ValueError(f"Invalid pg_lsn segment range: {pg_lsn}")
    return (hi << 32) | lo


def int_to_pg_lsn(lsn_int: int) -> str:
    """Format unsigned 64-bit integer as PostgreSQL 'X/Y' uppercase hex LSN."""
    if not (0 <= lsn_int <= 0xFFFFFFFFFFFFFFFF):
        raise ValueError(f"lsn_int out of 64-bit unsigned range: {lsn_int}")
    hi = (lsn_int >> 32) & 0xFFFFFFFF
    lo = lsn_int & 0xFFFFFFFF
    return f"{hi:X}/{lo:X}"


def validate_lsn_hex(lsn_hex: str) -> bool:
    return bool(LSN_HEX_PATTERN.fullmatch(lsn_hex))


def encode_lsn_hex(ver_tli: int, ver_lsn: str | int, ver_seq: int) -> str:
    """Encode (ver_tli, ver_lsn, ver_seq) into a 25-char zero-padded uppercase hex string."""
    if not (0 <= ver_tli <= 0xFFFF):
        raise ValueError(f"ver_tli out of range [0..65535]: {ver_tli}")
    lsn_u64 = pg_lsn_to_int(ver_lsn)
    if not (0 <= ver_seq <= 0xFFFFF):
        raise ValueError(f"ver_seq out of range [0..1048575]: {ver_seq}")
    return f"{ver_tli:04X}{lsn_u64:016X}{ver_seq:05X}"


@dataclass(frozen=True, order=True, slots=True)
class CompositeLSN:
    """Comparable 3-tuple LSN representation isomorphic to 25-char lsn_hex byte order."""

    ver_tli: int
    ver_lsn_int: int
    ver_seq: int

    @property
    def pg_lsn(self) -> str:
        return int_to_pg_lsn(self.ver_lsn_int)

    @property
    def lsn_hex(self) -> str:
        return encode_lsn_hex(self.ver_tli, self.ver_lsn_int, self.ver_seq)

    @classmethod
    def zero(cls) -> CompositeLSN:
        return cls(0, 0, 0)

    @classmethod
    def from_parts(cls, ver_tli: int, ver_lsn: str | int, ver_seq: int) -> CompositeLSN:
        return cls(ver_tli=ver_tli, ver_lsn_int=pg_lsn_to_int(ver_lsn), ver_seq=ver_seq)

    @classmethod
    def from_hex(cls, lsn_hex: str) -> CompositeLSN:
        return decode_lsn_hex(lsn_hex)


def decode_lsn_hex(lsn_hex: str) -> CompositeLSN:
    """Decode a 25-char uppercase hex string back to CompositeLSN."""
    if not validate_lsn_hex(lsn_hex):
        raise ValueError(f"Invalid 25-char lsn_hex: {lsn_hex!r}")
    ver_tli = int(lsn_hex[0:4], 16)
    ver_lsn_int = int(lsn_hex[4:20], 16)
    ver_seq = int(lsn_hex[20:25], 16)
    return CompositeLSN(ver_tli=ver_tli, ver_lsn_int=ver_lsn_int, ver_seq=ver_seq)


def compare_lsn_hex(a_hex: str, b_hex: str) -> int:
    """Compare two 25-char hex LSN strings (-1 if a < b, 0 if a == b, 1 if a > b)."""
    ca = decode_lsn_hex(a_hex.strip().upper())
    cb = decode_lsn_hex(b_hex.strip().upper())
    if ca < cb:
        return -1
    if ca > cb:
        return 1
    return 0
