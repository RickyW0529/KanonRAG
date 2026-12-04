"""Redis 7.x / TongRDS state cache and atomic Lua dual-watermark advancement (SPEC-007 & SPEC-012 §4.1)."""

from __future__ import annotations

import json
from typing import Any

import redis.asyncio as aioredis

from kanonrag.core.codecs.lsn import ZERO_LSN_HEX, validate_lsn_hex
from kanonrag.storage.ports.interfaces import WatermarkAdvanceResult

# Exact SPEC-007 §2.2 Lua atomic watermark advancement script
LUA_ADVANCE_WATERMARK = """
if string.len(ARGV[3]) ~= 25 or string.find(ARGV[3], '[^0-9A-F]') ~= nil then
    return redis.error_reply('ERR_INVALID_LSN_HEX_FORMAT')
end

local cur_epoch = tonumber(redis.call('HGET', KEYS[1], ARGV[1]) or '0')
local req_epoch = tonumber(ARGV[2])
if req_epoch ~= cur_epoch then
    return {0, 'STALE_EPOCH', redis.call('GET', KEYS[3]) or ''}
end

local old_lsn = redis.call('HGET', KEYS[2], ARGV[1])
if old_lsn and old_lsn >= ARGV[3] then
    return {0, 'NON_MONOTONIC_SKIPPED', redis.call('GET', KEYS[3]) or ''}
end

redis.call('HSET', KEYS[2], ARGV[1], ARGV[3])

local total_parts = tonumber(ARGV[4])
local all_entries = redis.call('HGETALL', KEYS[2])
local count = #all_entries / 2
if count < total_parts then
    return {1, 'WAITING_ALL_PARTITIONS', redis.call('GET', KEYS[3]) or ''}
end

local min_lsn = nil
for i = 2, #all_entries, 2 do
    local v = all_entries[i]
    if min_lsn == nil or v < min_lsn then
        min_lsn = v
    end
end

local prev_global = redis.call('GET', KEYS[3])
if prev_global == false or min_lsn > prev_global then
    redis.call('SET', KEYS[3], min_lsn)
    return {1, 'ADVANCED', min_lsn}
end
return {1, 'UNCHANGED', prev_global}
"""


class RedisStateStore:
    """Production Redis 7.x state store preserving cluster Hash Tags `{graph}` and `{doc}`."""

    def __init__(self, client: aioredis.Redis) -> None:
        self._redis = client
        self._advance_script = self._redis.register_script(LUA_ADVANCE_WATERMARK)

    @classmethod
    def from_url(cls, redis_url: str) -> RedisStateStore:
        client = aioredis.from_url(redis_url, decode_responses=True)
        return cls(client)

    @staticmethod
    def _wm_keys(domain: str) -> tuple[str, str, str]:
        if domain not in ("graph", "doc"):
            raise ValueError(f"Unsupported watermark domain: {domain!r}")
        return (
            f"wm:{{{domain}}}:epoch",
            f"wm:{{{domain}}}:lsn_hex",
            f"wm:{{{domain}}}:global_lsn_hex",
        )

    async def register_partition_epoch(self, domain: str, partition_id: int) -> int:
        epoch_key, _, _ = self._wm_keys(domain)
        val = await self._redis.hincrby(epoch_key, str(partition_id), 1)
        return int(val)

    async def get_partition_epoch(self, domain: str, partition_id: int) -> int:
        epoch_key, _, _ = self._wm_keys(domain)
        val = await self._redis.hget(epoch_key, str(partition_id))
        return int(val or 0)

    async def advance_watermark(
        self,
        domain: str,
        partition_id: int,
        worker_epoch: int,
        new_lsn_hex: str,
        total_partitions: int = 64,
    ) -> WatermarkAdvanceResult:
        if not validate_lsn_hex(new_lsn_hex):
            raise ValueError(f"ERR_INVALID_LSN_HEX_FORMAT: {new_lsn_hex!r}")
        keys = list(self._wm_keys(domain))
        raw = await self._advance_script(
            keys=keys,
            args=[str(partition_id), str(worker_epoch), new_lsn_hex, str(total_partitions)],
        )
        applied = bool(int(raw[0]))
        status = str(raw[1])
        global_lsn = str(raw[2]) if raw[2] else ZERO_LSN_HEX
        return WatermarkAdvanceResult(applied=applied, status=status, global_lsn_hex=global_lsn)

    async def get_dual_watermarks(self) -> tuple[str, str]:
        # Single-slot commands pipelined instead of cross-slot MGET (SPEC-008 §4.2)
        async with self._redis.pipeline(transaction=False) as pipe:
            pipe.get("wm:{graph}:global_lsn_hex")
            pipe.get("wm:{doc}:global_lsn_hex")
            g_val, d_val = await pipe.execute()
        return (g_val or ZERO_LSN_HEX, d_val or ZERO_LSN_HEX)

    async def get_breaker_window_sum(self, batch_source: str, minute_keys: list[str]) -> int:
        if not minute_keys:
            return 0
        # Use `{batch_source}` Redis Cluster Hash Tag so all 60 minute buckets share one CRC16 slot (#8/#22)
        redis_keys = [f"breaker:chg:{{{batch_source}}}:{mk}" for mk in minute_keys]
        vals = await self._redis.mget(redis_keys)
        return sum(int(v) for v in vals if v is not None)

    async def incr_breaker_bucket(
        self, batch_source: str, minute_key: str, delta: int, ttl_seconds: int = 3900
    ) -> int:
        rkey = f"breaker:chg:{{{batch_source}}}:{minute_key}"
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.incrby(rkey, delta)
            pipe.expire(rkey, ttl_seconds)
            res = await pipe.execute()
        return int(res[0])

    async def consume_override_token_once(
        self, token_digest: str, ttl_seconds: int = 3600
    ) -> bool:
        rkey = f"gov:override:used:{token_digest}"
        ok = await self._redis.set(rkey, "1", nx=True, ex=max(1, int(ttl_seconds)))
        return bool(ok)

    async def reserve_override_token(
        self, token_digest: str, idempotency_key: str, ttl_seconds: int = 3600
    ) -> bool:
        rkey = f"gov:override:used:{token_digest}"
        ttl = max(1, int(ttl_seconds))
        pend_val = f"PENDING:{idempotency_key}"
        ok = await self._redis.set(rkey, pend_val, nx=True, ex=ttl)
        if ok:
            return True
        cur = await self._redis.get(rkey)
        if cur == pend_val:
            await self._redis.expire(rkey, ttl)
            return True
        return False

    async def finalize_override_token(
        self, token_digest: str, ttl_seconds: int = 3600
    ) -> None:
        rkey = f"gov:override:used:{token_digest}"
        await self._redis.set(rkey, "1", ex=max(1, int(ttl_seconds)))

    async def release_override_token(self, token_digest: str, idempotency_key: str) -> None:
        rkey = f"gov:override:used:{token_digest}"
        pend_val = f"PENDING:{idempotency_key}"
        eval_fn = getattr(self._redis, "eval", None)
        if callable(eval_fn):
            await eval_fn(
                "if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('DEL', KEYS[1]) else return 0 end",
                1,
                rkey,
                pend_val,
            )
            return
        if await self._redis.get(rkey) == pend_val:
            await self._redis.delete(rkey)

    async def get_outbox_cursor(self) -> tuple[int, int]:
        raw = await self._redis.get("cdc:outbox:cursor")
        if not raw:
            return 0, 0
        scn_s, _, seq_s = str(raw).partition(":")
        try:
            return int(scn_s), int(seq_s or "0")
        except ValueError:
            return 0, 0

    async def set_outbox_cursor(self, last_scn: int, last_seq: int) -> None:
        await self._redis.set("cdc:outbox:cursor", f"{int(last_scn)}:{int(last_seq)}")

    async def read_session_turns(
        self,
        caller_id: str,
        org_code: str,
        session_id: str,
        max_turns: int = 5,
        ttl_seconds: int = 1800,
    ) -> list[dict[str, Any]]:
        skey = f"sess:{caller_id}:{org_code}:{session_id}"
        async with self._redis.pipeline(transaction=False) as pipe:
            pipe.lrange(skey, 0, max_turns - 1)
            pipe.expire(skey, ttl_seconds)
            items, _ = await pipe.execute()
        return [json.loads(item) for item in (items or [])]

    async def append_session_turn(
        self,
        caller_id: str,
        org_code: str,
        session_id: str,
        turn_summary: dict[str, Any],
        max_turns: int = 5,
        ttl_seconds: int = 1800,
    ) -> None:
        skey = f"sess:{caller_id}:{org_code}:{session_id}"
        serialized = json.dumps(turn_summary, ensure_ascii=False)
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.lpush(skey, serialized)
            pipe.ltrim(skey, 0, max_turns - 1)
            pipe.expire(skey, ttl_seconds)
            await pipe.execute()

    async def close(self) -> None:
        await self._redis.aclose()
