"""Production Kafka 64-partition FIFO EventBus (`aiokafka`) & MinIO/S3 ObjectStore (`SPEC-005`, `SPEC-012`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
from aiokafka import AIOKafkaConsumer, AIOKafkaProducer, TopicPartition

from kanonrag.core.domain.models import CdcEventEnvelope

CDC_TOPIC = "kb.cdc.events.v1"
DOC_PARSE_TOPIC = "kb.doc.parse.v1"


class KafkaEventBus:
    """Production Kafka 3.x KRaft event bus with explicit partition assignment and acks=all."""

    def __init__(self, bootstrap_servers: str, num_partitions: int = 64) -> None:
        self._bootstrap = bootstrap_servers
        self._num_partitions = num_partitions
        self._producer: AIOKafkaProducer | None = None
        self._cdc_consumers: dict[tuple[str, int], AIOKafkaConsumer] = {}
        self._doc_consumer: AIOKafkaConsumer | None = None

    async def start(self) -> None:
        self._producer = AIOKafkaProducer(
            bootstrap_servers=self._bootstrap,
            acks="all",
            enable_idempotence=True,
        )
        await self._producer.start()

    async def close(self) -> None:
        if self._producer is not None:
            await self._producer.stop()
        for c in self._cdc_consumers.values():
            await c.stop()
        if self._doc_consumer is not None:
            await self._doc_consumer.stop()

    async def publish_cdc_event(self, partition_id: int, envelope: CdcEventEnvelope) -> None:
        if self._producer is None:
            await self.start()
        assert self._producer is not None
        raw = json.dumps(envelope.to_dict(), ensure_ascii=False).encode("utf-8")
        headers = [
            ("event_type", envelope.event_type.encode("utf-8")),
            ("lsn_hex", envelope.lsn_hex.encode("utf-8")),
        ]
        await self._producer.send_and_wait(
            CDC_TOPIC, value=raw, partition=partition_id, headers=headers
        )

    async def _get_cdc_consumer(self, group: str, partition_id: int) -> AIOKafkaConsumer:
        key = (group, partition_id)
        if key not in self._cdc_consumers:
            consumer = AIOKafkaConsumer(
                bootstrap_servers=self._bootstrap,
                group_id=group,
                enable_auto_commit=True,
                auto_offset_reset="earliest",
            )
            await consumer.start()
            consumer.assign([TopicPartition(CDC_TOPIC, partition_id)])
            self._cdc_consumers[key] = consumer
        return self._cdc_consumers[key]

    async def poll_cdc_partition(
        self, consumer_group: str, partition_id: int, max_records: int = 100
    ) -> list[CdcEventEnvelope]:
        consumer = await self._get_cdc_consumer(consumer_group, partition_id)
        tp = TopicPartition(CDC_TOPIC, partition_id)
        records_map = await consumer.getmany(tp, timeout_ms=25, max_records=max_records)
        out: list[CdcEventEnvelope] = []
        for msg in records_map.get(tp, []):
            d = json.loads(msg.value.decode("utf-8"))
            out.append(
                CdcEventEnvelope(
                    event_id=d["event_id"],
                    event_type=d["event_type"],
                    routing_key=d["routing_key"],
                    ver_tli=int(d["ver_tli"]),
                    ver_lsn=str(d["ver_lsn"]),
                    ver_seq=int(d["ver_seq"]),
                    lsn_hex=d["lsn_hex"],
                    force_idempotent_overwrite=bool(d.get("force_idempotent_overwrite", False)),
                    emitted_at_ms=int(d["emitted_at_ms"]),
                    payload=dict(d["payload"]),
                    partition_id=partition_id,
                )
            )
        return out

    async def reset_consumer_group_to_lsn(self, consumer_group: str, min_lsn_hex: str) -> None:
        for p in range(self._num_partitions):
            consumer = await self._get_cdc_consumer(consumer_group, p)
            await consumer.seek_to_beginning(TopicPartition(CDC_TOPIC, p))

    async def publish_doc_parse_task(self, task: dict[str, Any]) -> None:
        if self._producer is None:
            await self.start()
        assert self._producer is not None
        raw = json.dumps(task, ensure_ascii=False).encode("utf-8")
        key = str(task.get("doc_id", "")).encode("utf-8")
        await self._producer.send_and_wait(DOC_PARSE_TOPIC, key=key, value=raw)

    async def poll_doc_parse_tasks(self, max_records: int = 10) -> list[dict[str, Any]]:
        if self._doc_consumer is None:
            self._doc_consumer = AIOKafkaConsumer(
                DOC_PARSE_TOPIC,
                bootstrap_servers=self._bootstrap,
                group_id="cg-doc-parser-v1",
                enable_auto_commit=True,
                auto_offset_reset="earliest",
            )
            await self._doc_consumer.start()
        records_map = await self._doc_consumer.getmany(timeout_ms=50, max_records=max_records)
        out: list[dict[str, Any]] = []
        for msgs in records_map.values():
            for m in msgs:
                out.append(json.loads(m.value.decode("utf-8")))
        return out


class MinioHttpObjectStore:
    """S3 / MinIO HTTP object store client supporting `s3://bucket/key` and local paths."""

    def __init__(self, endpoint_url: str) -> None:
        self._endpoint = endpoint_url.rstrip("/")
        self._client = httpx.AsyncClient(timeout=30.0)

    async def put_object(self, bucket: str, key: str, data: bytes) -> str:
        sha = __import__("hashlib").sha256(data).hexdigest()
        url = f"{self._endpoint}/{bucket}/{key.lstrip('/')}"
        resp = await self._client.put(url, content=data, headers={"x-amz-meta-sha256": sha})
        resp.raise_for_status()
        return f"s3://{bucket}/{key.lstrip('/')}"

    async def get_object(self, bucket: str, key: str) -> bytes:
        url = f"{self._endpoint}/{bucket}/{key.lstrip('/')}"
        resp = await self._client.get(url)
        resp.raise_for_status()
        return resp.content

    async def get_uri_bytes(self, uri: str) -> bytes:
        if uri.startswith("s3://"):
            without = uri.removeprefix("s3://")
            bucket, key = without.split("/", 1)
            return await self.get_object(bucket, key)
        if uri.startswith(("http://", "https://")):
            resp = await self._client.get(uri)
            resp.raise_for_status()
            return resp.content
        p = Path(uri.removeprefix("file://"))
        return p.read_bytes()

    async def close(self) -> None:
        await self._client.aclose()
