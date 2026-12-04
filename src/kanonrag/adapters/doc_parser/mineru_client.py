"""MinerU / Docling container client and Zstandard >256KB step-journal spillover (SPEC-004 & SPEC-012 §4.2)."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import httpx
import zstandard as zstd

from kanonrag.adapters.doc_parser.layout_merger import (
    LayoutQualityGateError,
    parse_structured_document_bytes,
)
from kanonrag.core.codecs.ids import parse_and_validate_s3_uri
from kanonrag.core.config.settings import KanonSettings
from kanonrag.storage.ports.interfaces import ObjectStorePort


class DocumentParserAdapter:
    """Fetches raw document bytes, parses layout/tables, and manages Zstd journal spillover."""

    def __init__(
        self,
        settings: KanonSettings,
        objects: ObjectStorePort,
        *,
        use_remote_mineru: bool = False,
    ) -> None:
        self._settings = settings
        self._objects = objects
        self._use_remote = use_remote_mineru
        self._compressor = zstd.ZstdCompressor(level=3)
        self._decompressor = zstd.ZstdDecompressor()

    async def parse_document_uri(
        self,
        content_uri: str,
        *,
        expected_sha256: str | None = None,
    ) -> dict[str, Any]:
        parse_and_validate_s3_uri(content_uri, allowed_buckets=("kb-raw-docs",))
        raw_bytes = await self._objects.get_uri_bytes(content_uri)
        if expected_sha256 is not None:
            actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            if actual_sha256 != expected_sha256.strip().lower():
                raise LayoutQualityGateError(
                    "CONTENT_SHA256_MISMATCH",
                    min_ocr=0.0,
                )
        if self._use_remote:
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(
                    f"{self._settings.mineru_endpoint.rstrip('/')}/v1/parse",
                    content=raw_bytes,
                    headers={"Content-Type": "application/octet-stream"},
                )
                resp.raise_for_status()
                raw_bytes = resp.content
        return parse_structured_document_bytes(
            raw_bytes, ocr_threshold=self._settings.ingest_ocr_min_page_confidence
        )

    async def pack_step_artifact(
        self,
        doc_id: str,
        content_sha256: str,
        step_name: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Store inline if <= 256 KB; otherwise Zstd-compress into `kb-step-journal` (SPEC-004 §1)."""
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if len(encoded) <= self._settings.ingest_journal_inline_max_bytes:
            return payload
        compressed = self._compressor.compress(encoded)
        key = f"journal/{doc_id}/{content_sha256}/{step_name}.json.zst"
        uri = await self._objects.put_object("kb-step-journal", key, compressed)
        return {"__spillover_zst_uri__": uri, "uncompressed_bytes": len(encoded)}

    async def unpack_step_artifact(self, artifact_payload: dict[str, Any] | None) -> dict[str, Any]:
        if not artifact_payload:
            return {}
        uri = artifact_payload.get("__spillover_zst_uri__")
        if not uri:
            return artifact_payload
        parse_and_validate_s3_uri(str(uri), allowed_buckets=("kb-step-journal",))
        compressed = await self._objects.get_uri_bytes(str(uri))
        decompressed = self._decompressor.decompress(compressed)
        return json.loads(decompressed.decode("utf-8"))
