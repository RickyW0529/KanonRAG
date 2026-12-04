"""Production Kafka 64-partition FIFO EventBus (`aiokafka`) & MinIO/S3 ObjectStore (`SPEC-005`, `SPEC-012`)."""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote, urlsplit

import httpx
from aiokafka import (
    AIOKafkaConsumer,
    AIOKafkaProducer,
    ConsumerRebalanceListener,
    TopicPartition,
)
from aiokafka.errors import CommitFailedError, IllegalStateError

from kanonrag.core.codecs.ids import parse_and_validate_s3_uri
from kanonrag.core.domain.models import CdcEventEnvelope

CDC_TOPIC = "kb.cdc.events.v1"
DOC_PARSE_TOPIC = "kb.doc.parse.v1"
_ALLOWED_S3_BUCKETS = ("kb-raw-docs", "kb-step-journal")


class _CdcRebalanceListener(ConsumerRebalanceListener):
    def __init__(
        self,
        group: str,
        domain: str,
        callback: Callable[[str, list[int]], Awaitable[None]] | None,
        on_revoked: Callable[[str, list[int]], None] | None = None,
    ) -> None:
        self._group = group
        self._domain = domain
        self._callback = callback
        self._on_revoked = on_revoked

    async def on_partitions_revoked(self, revoked: set[TopicPartition]) -> None:
        if self._on_revoked is not None and revoked:
            self._on_revoked(self._group, sorted(tp.partition for tp in revoked))

    async def on_partitions_assigned(self, assigned: set[TopicPartition]) -> None:
        if self._callback is not None and assigned:
            pids = sorted(tp.partition for tp in assigned)
            await self._callback(self._domain, pids)


class KafkaEventBus:
    """Production Kafka 3.x KRaft event bus with dynamic consumer groups, manual commit & acks=all."""

    def __init__(
        self,
        bootstrap_servers: str,
        num_partitions: int = 64,
        *,
        rebalance_callback: Callable[[str, list[int]], Awaitable[None]] | None = None,
    ) -> None:
        self._bootstrap = bootstrap_servers
        self._num_partitions = num_partitions
        self._rebalance_callback = rebalance_callback
        self._producer: AIOKafkaProducer | None = None
        self._cdc_group_consumers: dict[str, AIOKafkaConsumer] = {}
        self._last_polled_offsets: dict[tuple[str, int], int] = {}
        self._prefetched_msgs: dict[tuple[str, int], list[Any]] = {}
        self._polled_empty_partitions: set[tuple[str, int]] = set()
        self._min_lsn_filters: dict[str, str] = {}
        self._doc_consumer: AIOKafkaConsumer | None = None
        self._doc_delivery_seq: int = 0
        self._doc_inflight_by_id: dict[int, tuple[TopicPartition, int]] = {}
        self._doc_task_obj_to_id: dict[int, int] = {}
        self._doc_docid_to_ids: dict[str, list[int]] = {}
        self._doc_tp_unacked: dict[TopicPartition, set[int]] = {}
        self._doc_tp_highest_acked: dict[TopicPartition, int] = {}
        self._doc_tp_committed: dict[TopicPartition, int] = {}
        self._doc_tp_nack_floor: dict[TopicPartition, int] = {}

    def _clear_revoked_partition_state(self, group: str, pids: list[int]) -> None:
        for pid in pids:
            self._last_polled_offsets.pop((group, pid), None)
            self._prefetched_msgs.pop((group, pid), None)
            self._polled_empty_partitions.discard((group, pid))

    def attach_rebalance_callback(
        self, callback: Callable[[str, list[int]], Awaitable[None]]
    ) -> None:
        self._rebalance_callback = callback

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
        for c in self._cdc_group_consumers.values():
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

    async def _get_group_consumer(self, group: str) -> AIOKafkaConsumer:
        if group not in self._cdc_group_consumers:
            is_catchup = "catchup" in group
            consumer = AIOKafkaConsumer(
                bootstrap_servers=self._bootstrap,
                group_id=None if is_catchup else group,
                enable_auto_commit=False,
                auto_offset_reset="earliest",
            )
            await consumer.start()
            if is_catchup and hasattr(consumer, "assign"):
                consumer.assign(
                    [TopicPartition(CDC_TOPIC, p) for p in range(self._num_partitions)]
                )
            else:
                domain = "graph" if "graph" in group else "doc"
                listener = _CdcRebalanceListener(
                    group,
                    domain,
                    None if is_catchup else self._rebalance_callback,
                    on_revoked=self._clear_revoked_partition_state,
                )
                consumer.subscribe([CDC_TOPIC], listener=listener)
            self._cdc_group_consumers[group] = consumer
        return self._cdc_group_consumers[group]

    async def _fetch_partition_raw_msgs(
        self,
        consumer: AIOKafkaConsumer,
        consumer_group: str,
        partition_id: int,
        tp: TopicPartition,
        assigned: Any,
        max_records: int,
    ) -> list[Any]:
        buffered = self._prefetched_msgs.get((consumer_group, partition_id))
        if buffered:
            msgs = buffered[:max_records]
            if len(buffered) <= max_records:
                self._prefetched_msgs.pop((consumer_group, partition_id), None)
            else:
                self._prefetched_msgs[(consumer_group, partition_id)] = buffered[max_records:]
            return msgs

        if (consumer_group, partition_id) in self._polled_empty_partitions:
            self._polled_empty_partitions.discard((consumer_group, partition_id))
            return []

        is_catchup = "catchup" in consumer_group
        if is_catchup:
            records_map = await consumer.getmany(tp, timeout_ms=25, max_records=max_records)
            if tp in records_map:
                return list(records_map[tp])
            if None in records_map:
                return list(records_map[None])  # type: ignore[index]
            return []

        # Single bulk `getmany` across all assigned partitions to avoid 64 x 25ms serial polls (#16)
        bulk_cap = max(max_records, min(max_records * 8, 2000))
        records_map = await consumer.getmany(timeout_ms=25, max_records=bulk_cap)
        received_pids: set[int] = set()
        total_fetched = 0
        for r_tp, r_msgs in records_map.items():
            if not r_msgs:
                continue
            total_fetched += len(r_msgs)
            r_pid = partition_id if r_tp is None else int(r_tp.partition)
            received_pids.add(r_pid)
            self._prefetched_msgs.setdefault((consumer_group, r_pid), []).extend(r_msgs)
            self._polled_empty_partitions.discard((consumer_group, r_pid))

        if assigned and total_fetched < bulk_cap:
            for a_tp in assigned:
                a_pid = int(a_tp.partition)
                if (
                    a_pid != partition_id
                    and a_pid not in received_pids
                    and not self._prefetched_msgs.get((consumer_group, a_pid))
                ):
                    self._polled_empty_partitions.add((consumer_group, a_pid))

        buffered_after = self._prefetched_msgs.get((consumer_group, partition_id))
        if not buffered_after:
            return []
        msgs = buffered_after[:max_records]
        if len(buffered_after) <= max_records:
            self._prefetched_msgs.pop((consumer_group, partition_id), None)
        else:
            self._prefetched_msgs[(consumer_group, partition_id)] = buffered_after[max_records:]
        return msgs

    async def poll_cdc_partition(
        self, consumer_group: str, partition_id: int, max_records: int = 100
    ) -> list[CdcEventEnvelope]:
        consumer = await self._get_group_consumer(consumer_group)
        tp = TopicPartition(CDC_TOPIC, partition_id)
        assigned = consumer.assignment()
        if not assigned:
            # Drive initial consumer-group join/rebalance once without dropping prefetched messages
            boot_map = await consumer.getmany(timeout_ms=10, max_records=max_records)
            for boot_tp, boot_msgs in boot_map.items():
                if boot_msgs:
                    b_pid = partition_id if boot_tp is None else int(boot_tp.partition)
                    self._prefetched_msgs.setdefault(
                        (consumer_group, b_pid), []
                    ).extend(boot_msgs)
            assigned = consumer.assignment()
        if assigned is not None and tp not in assigned:
            return []

        min_lsn = self._min_lsn_filters.get(consumer_group)
        highwater: int | None = None
        if min_lsn and hasattr(consumer, "end_offsets"):
            try:
                end_map = await consumer.end_offsets([tp])
                if end_map and tp in end_map:
                    highwater = int(end_map[tp])
            except Exception:
                highwater = None

        out: list[CdcEventEnvelope] = []
        while True:
            msgs = await self._fetch_partition_raw_msgs(
                consumer, consumer_group, partition_id, tp, assigned, max_records
            )
            if not msgs:
                return out
            next_off = int(msgs[-1].offset) + 1
            self._last_polled_offsets[(consumer_group, partition_id)] = next_off
            for msg in msgs:
                d = json.loads(msg.value.decode("utf-8"))
                if min_lsn and str(d["lsn_hex"]) < min_lsn:
                    continue
                out.append(
                    CdcEventEnvelope(
                        event_id=d["event_id"],
                        event_type=d["event_type"],
                        routing_key=d["routing_key"],
                        ver_tli=int(d["ver_tli"]),
                        ver_lsn=str(d["ver_lsn"]),
                        ver_seq=int(d["ver_seq"]),
                        lsn_hex=d["lsn_hex"],
                        force_idempotent_overwrite=bool(
                            d.get("force_idempotent_overwrite", False)
                        ),
                        emitted_at_ms=int(d["emitted_at_ms"]),
                        payload=dict(d["payload"]),
                        partition_id=partition_id,
                    )
                )
            if out or not min_lsn:
                return out
            if highwater is not None and next_off >= highwater:
                return out
            # All records in `msgs` were `< min_lsn`; keep advancing until >= min_lsn or partition end (#25)

    async def ack_cdc_partition(self, consumer_group: str, partition_id: int) -> None:
        next_offset = self._last_polled_offsets.pop((consumer_group, partition_id), None)
        if next_offset is None or "catchup" in consumer_group:
            return
        consumer = self._cdc_group_consumers.get(consumer_group)
        if consumer is not None:
            tp = TopicPartition(CDC_TOPIC, partition_id)
            assigned = consumer.assignment()
            if assigned is not None and tp not in assigned:
                return
            try:
                await consumer.commit({tp: next_offset})
            except (CommitFailedError, IllegalStateError):
                # Partition ownership transferred during rebalance; new owner fenced via WatermarkController epoch
                return

    async def reset_consumer_group_to_lsn(
        self,
        consumer_group: str,
        min_lsn_hex: str,
        *,
        snapshot_epoch_ms: int | None = None,
    ) -> None:
        self._min_lsn_filters[consumer_group] = min_lsn_hex
        for p in range(self._num_partitions):
            self._prefetched_msgs.pop((consumer_group, p), None)
            self._polled_empty_partitions.discard((consumer_group, p))
            self._last_polled_offsets.pop((consumer_group, p), None)
        consumer = await self._get_group_consumer(consumer_group)
        tps = list(consumer.assignment()) or [
            TopicPartition(CDC_TOPIC, p) for p in range(self._num_partitions)
        ]
        if snapshot_epoch_ms is not None and hasattr(consumer, "offsets_for_times"):
            target_ts = max(0, int(snapshot_epoch_ms) - 5000)
            ts_map = await consumer.offsets_for_times({tp: target_ts for tp in tps})
            for tp in tps:
                if ts_map and tp in ts_map:
                    off_and_ts = ts_map[tp]
                    if off_and_ts is not None and getattr(off_and_ts, "offset", None) is not None:
                        consumer.seek(tp, int(off_and_ts.offset))
                    elif hasattr(consumer, "seek_to_end"):
                        await consumer.seek_to_end(tp)
                    elif hasattr(consumer, "end_offsets"):
                        end_map = await consumer.end_offsets([tp])
                        if end_map and tp in end_map:
                            consumer.seek(tp, int(end_map[tp]))
                elif hasattr(consumer, "seek_to_beginning"):
                    await consumer.seek_to_beginning(tp)
                elif hasattr(consumer, "seek"):
                    consumer.seek(tp, 0)
        else:
            for tp in tps:
                if hasattr(consumer, "seek_to_beginning"):
                    await consumer.seek_to_beginning(tp)
                elif hasattr(consumer, "seek"):
                    consumer.seek(tp, 0)

    async def close_consumer_group(self, consumer_group: str) -> None:
        self._min_lsn_filters.pop(consumer_group, None)
        for p in range(self._num_partitions):
            self._prefetched_msgs.pop((consumer_group, p), None)
            self._polled_empty_partitions.discard((consumer_group, p))
            self._last_polled_offsets.pop((consumer_group, p), None)
        consumer = self._cdc_group_consumers.pop(consumer_group, None)
        if consumer is not None:
            await consumer.stop()

    async def publish_doc_parse_task(self, task: dict[str, Any]) -> None:
        if self._producer is None:
            await self.start()
        assert self._producer is not None
        raw = json.dumps(task, ensure_ascii=False).encode("utf-8")
        key = str(task.get("doc_id", "")).encode("utf-8")
        await self._producer.send_and_wait(DOC_PARSE_TOPIC, key=key, value=raw)

    def _pop_doc_delivery_id(self, task: dict[str, Any]) -> int | None:
        did = self._doc_task_obj_to_id.pop(id(task), None)
        doc_id = str(task.get("doc_id", ""))
        id_list = self._doc_docid_to_ids.get(doc_id)
        if did is not None:
            if id_list and did in id_list:
                id_list.remove(did)
                if not id_list:
                    self._doc_docid_to_ids.pop(doc_id, None)
            return did
        if id_list:
            popped = id_list.pop(0)
            if not id_list:
                self._doc_docid_to_ids.pop(doc_id, None)
            for obj_key, mapped_did in list(self._doc_task_obj_to_id.items()):
                if mapped_did == popped:
                    self._doc_task_obj_to_id.pop(obj_key, None)
            return popped
        return None

    async def poll_doc_parse_tasks(self, max_records: int = 10) -> list[dict[str, Any]]:
        if self._doc_consumer is None:
            self._doc_consumer = AIOKafkaConsumer(
                DOC_PARSE_TOPIC,
                bootstrap_servers=self._bootstrap,
                group_id="cg-doc-parser-v1",
                enable_auto_commit=False,
                auto_offset_reset="earliest",
            )
            await self._doc_consumer.start()
        records_map = await self._doc_consumer.getmany(timeout_ms=50, max_records=max_records)
        out: list[dict[str, Any]] = []
        for tp, msgs in records_map.items():
            eff_tp = tp if tp is not None else TopicPartition(DOC_PARSE_TOPIC, 0)
            if msgs:
                self._doc_tp_nack_floor.pop(eff_tp, None)
            for m in msgs:
                payload = json.loads(m.value.decode("utf-8"))
                off = int(m.offset)
                self._doc_delivery_seq += 1
                did = self._doc_delivery_seq
                self._doc_inflight_by_id[did] = (eff_tp, off)
                self._doc_task_obj_to_id[id(payload)] = did
                self._doc_docid_to_ids.setdefault(str(payload.get("doc_id", "")), []).append(did)
                self._doc_tp_unacked.setdefault(eff_tp, set()).add(off)
                out.append(payload)
        return out

    async def ack_doc_parse_task(self, task: dict[str, Any]) -> None:
        did = self._pop_doc_delivery_id(task)
        if did is None:
            return
        info = self._doc_inflight_by_id.pop(did, None)
        if info is None:
            return
        tp, off = info
        unacked = self._doc_tp_unacked.get(tp)
        if unacked is not None:
            unacked.discard(off)
        self._doc_tp_highest_acked[tp] = max(self._doc_tp_highest_acked.get(tp, -1), off + 1)
        safe_commit = (
            min(unacked) if unacked else self._doc_tp_highest_acked.get(tp, off + 1)
        )
        if self._doc_consumer is not None and safe_commit > self._doc_tp_committed.get(tp, -1):
            try:
                await self._doc_consumer.commit({tp: safe_commit})
                self._doc_tp_committed[tp] = safe_commit
            except (CommitFailedError, IllegalStateError):
                return

    async def nack_doc_parse_task(self, task: dict[str, Any]) -> None:
        did = self._pop_doc_delivery_id(task)
        if did is None:
            return
        info = self._doc_inflight_by_id.pop(did, None)
        if info is None:
            return
        tp, off = info
        unacked = self._doc_tp_unacked.get(tp)
        if unacked is not None:
            unacked.discard(off)
        prev_floor = self._doc_tp_nack_floor.get(tp)
        target_off = min(
            [off, *(unacked or ()), *([prev_floor] if prev_floor is not None else [])]
        )
        self._doc_tp_nack_floor[tp] = target_off
        if self._doc_consumer is not None and hasattr(self._doc_consumer, "seek"):
            try:
                self._doc_consumer.seek(tp, target_off)
            except Exception:
                return


def _hmac_sha256(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


class MinioHttpObjectStore:
    """S3 / MinIO HTTP object store client with AWS SigV4 signing and local path support."""

    def __init__(
        self,
        endpoint_url: str,
        *,
        access_key: str | None = None,
        secret_key: str | None = None,
        region: str = "us-east-1",
    ) -> None:
        self._endpoint = endpoint_url.rstrip("/")
        self._access_key = access_key
        self._secret_key = secret_key
        self._region = region
        self._client = httpx.AsyncClient(timeout=30.0)

    def _build_s3_headers(
        self, method: str, url: str, payload_bytes: bytes, extra_headers: dict[str, str] | None = None
    ) -> dict[str, str]:
        payload_hash = hashlib.sha256(payload_bytes).hexdigest()
        headers: dict[str, str] = {"x-amz-content-sha256": payload_hash}
        if extra_headers:
            headers.update(extra_headers)
        if not self._access_key or not self._secret_key:
            return headers

        parsed = urlsplit(url)
        now = datetime.now(UTC)
        amz_date = now.strftime("%Y%m%dT%H%M%SZ")
        date_stamp = now.strftime("%Y%m%d")
        headers["host"] = parsed.netloc
        headers["x-amz-date"] = amz_date

        canon_uri = quote(parsed.path or "/", safe="/-_.~")
        canon_headers_items = sorted((k.lower(), v.strip()) for k, v in headers.items())
        canon_headers = "".join(f"{k}:{v}\n" for k, v in canon_headers_items)
        signed_headers = ";".join(k for k, _ in canon_headers_items)
        canon_req = (
            f"{method.upper()}\n{canon_uri}\n{parsed.query}\n"
            f"{canon_headers}\n{signed_headers}\n{payload_hash}"
        )

        cred_scope = f"{date_stamp}/{self._region}/s3/aws4_request"
        req_digest = hashlib.sha256(canon_req.encode()).hexdigest()
        string_to_sign = f"AWS4-HMAC-SHA256\n{amz_date}\n{cred_scope}\n{req_digest}"
        k_date = _hmac_sha256(f"AWS4{self._secret_key}".encode(), date_stamp)
        k_region = _hmac_sha256(k_date, self._region)
        k_service = _hmac_sha256(k_region, "s3")
        k_signing = _hmac_sha256(k_service, "aws4_request")
        signature = hmac.new(
            k_signing, string_to_sign.encode("utf-8"), hashlib.sha256
        ).hexdigest()

        headers["Authorization"] = (
            f"AWS4-HMAC-SHA256 Credential={self._access_key}/{cred_scope}, "
            f"SignedHeaders={signed_headers}, Signature={signature}"
        )
        return headers

    async def put_object(self, bucket: str, key: str, data: bytes) -> str:
        norm_bucket, norm_key = parse_and_validate_s3_uri(
            f"s3://{bucket}/{key.lstrip('/')}",
            allowed_buckets=_ALLOWED_S3_BUCKETS,
        )
        sha = hashlib.sha256(data).hexdigest()
        url = f"{self._endpoint}/{norm_bucket}/{norm_key}"
        headers = self._build_s3_headers("PUT", url, data, {"x-amz-meta-sha256": sha})
        resp = await self._client.put(url, content=data, headers=headers)
        resp.raise_for_status()
        return f"s3://{norm_bucket}/{norm_key}"

    async def get_object(self, bucket: str, key: str) -> bytes:
        norm_bucket, norm_key = parse_and_validate_s3_uri(
            f"s3://{bucket}/{key.lstrip('/')}",
            allowed_buckets=_ALLOWED_S3_BUCKETS,
        )
        url = f"{self._endpoint}/{norm_bucket}/{norm_key}"
        headers = self._build_s3_headers("GET", url, b"")
        resp = await self._client.get(url, headers=headers)
        if resp.status_code == 404:
            raise FileNotFoundError(f"Object not found: s3://{norm_bucket}/{norm_key}")
        resp.raise_for_status()
        return resp.content

    async def get_uri_bytes(self, uri: str) -> bytes:
        bucket, key = parse_and_validate_s3_uri(uri, allowed_buckets=_ALLOWED_S3_BUCKETS)
        return await self.get_object(bucket, key)

    async def close(self) -> None:
        await self._client.aclose()
