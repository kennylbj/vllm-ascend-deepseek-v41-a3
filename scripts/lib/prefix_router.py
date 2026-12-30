#!/usr/bin/env python3
"""Prefix/KV-aware router for an externally load-balanced vLLM DP deployment.

Architecture
------------
    client -> this router (:8021) -> vLLM API ranks 0-3 (:8022-8025)

Each vLLM rank publishes KV cache events over ZMQ. The router tracks the
sequence of prefix blocks cached by each rank and scores every rank for each
request:

    score(rank) = uncached prompt tokens on that rank
                  + prefill_weight * prompt tokens already queued for prefill there
                  + sat_penalty    if the rank is KV-saturated or has a queue

and sends the request to the lowest score (policy ``cost``, the default).
A rank above the KV high watermark is bypassed when a healthy rank has
confirmed headroom for the full input. The previous request-count policy
(prefix affinity unless the active-request gap exceeds --max-skew) is kept as
``--policy legacy``.

Why tokens and not request counts: with DP+EP the two engines step in lockstep,
a 16K-token prefill chunk on either rank stalls decode on both, and KV capacity
(not --max-num-seqs) limits concurrency. Two ranks can hold the same number of
requests while one is KV-saturated and queueing.

The router is OpenAI-compatible: it transparently proxies chat/completions,
completions, models, metrics and streaming SSE responses. It does not require
duplicated model output logic.

Dependencies (host Python):
    aiohttp, pyzmq, msgspec

Usage:
    python3 scripts/lib/prefix_router.py \
        --listen 8021 \
        --upstream http://127.0.0.1:8022 \
        --upstream http://127.0.0.1:8023 \
        --upstream http://127.0.0.1:8024 \
        --upstream http://127.0.0.1:8025 \
        --kv-events tcp://127.0.0.1:5557 \
        --kv-events tcp://127.0.0.1:5558 \
        --kv-events tcp://127.0.0.1:5559 \
        --kv-events tcp://127.0.0.1:5560 \
        --model dsv41
"""

from __future__ import annotations

import argparse
import array
import asyncio
import hashlib
import itertools
import json
import logging
import os
import re
import sys
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from typing import Annotated, Any

import aiohttp
import msgspec
import zmq
import zmq.asyncio
from aiohttp import web

HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length",
}
COMPLETION_PATHS = {"/v1/chat/completions", "/v1/completions"}
BLOCK_SIZE = 128
# Upper bound on LIVE prefix digests per rank. A rank normally holds a few
# thousand (KV pool / block size); the bound is a safety net against leaked
# digests (lost BlockRemoved events), so overflow evicts the oldest entries
# instead of forgetting everything.
MAX_DIGESTS = 200_000
EVICT_FRACTION = 0.10
MAX_STICKY = 50_000
MAX_TOKEN_CACHE_ENTRIES = 1_024
MAX_TOKEN_CACHE_TOKENS = 2_000_000
MAX_CACHED_PROMPT_TOKENS = 16_384
LOAD_STALE_S = 10.0          # ignore scraped load older than this

# Idle keep-alive connections are closed by uvicorn after 5 s by default; keep
# the router's pool below that or a request can race a closing socket and fail
# with "Broken pipe" (seen in production).
KEEPALIVE_TIMEOUT_S = 4

# Connection errors eligible for retries on read-only requests.
STALE_CONNECTION_ERRORS = (aiohttp.ServerDisconnectedError, aiohttp.ClientOSError) + tuple(
    getattr(aiohttp, name) for name in ("ClientConnectionResetError",) if hasattr(aiohttp, name))

logger = logging.getLogger("prefix_router")

_METRIC_LINE = re.compile(
    r"^(vllm:kv_cache_usage_perc|vllm:num_requests_waiting|vllm:num_requests_running)"
    r"(?:\{[^}]*\})?\s+([-+0-9.eE]+|NaN|nan)\s*$"
)
_METRIC_SAMPLE = re.compile(
    r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{((?:[^"{}]|"(?:\\.|[^"\\])*")*)\})?([ \t]+.*)$'
)
_METRIC_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*"((?:\\.|[^"\\])*)"')


class _TokenResult(msgspec.Struct):
    tokens: list[Annotated[int, msgspec.Meta(ge=0, le=4294967295)]]


_TOKEN_JSON = msgspec.json.Decoder(_TokenResult)


async def _read_tokens(resp: aiohttp.ClientResponse) -> list[int]:
    # Decode only our internal endpoint. Keep the client body and SSE untouched.
    if resp.content_type == "application/json" and resp.charset in (None, "utf-8", "utf8"):
        return _TOKEN_JSON.decode(await resp.read()).tokens
    return msgspec.convert(await resp.json(), _TokenResult).tokens


def block_digest(previous: bytes, tokens: list[int]) -> bytes:
    payload = array.array("I", tokens).tobytes()
    return hashlib.blake2b(previous + payload, digest_size=16).digest()


def prefix_digests(tokens: list[int], block_size: int = BLOCK_SIZE) -> list[bytes]:
    out: list[bytes] = []
    previous = b""
    blocks = len(tokens) // block_size
    # Match block_digest's native unsigned encoding, ignoring a partial tail.
    buf = memoryview(array.array("I", tokens))
    for i in range(blocks):
        h = hashlib.blake2b(previous, digest_size=16)
        h.update(buf[i * block_size:(i + 1) * block_size])
        previous = h.digest()
        out.append(previous)
    return out


def window_blocks(sliding_window: Any, block_size: int) -> int | None:
    """Trailing blocks a KV cache group needs for a prefix hit.

    None means the group has no sliding window and needs the whole prefix.
    Otherwise this is vLLM's ``cdiv(window_size - 1, block_size)``.
    """
    if not sliding_window:
        return None
    return max(1, (int(sliding_window) - 1 + block_size - 1) // block_size)


def window_hit(held: dict[bytes, int], digests: list[bytes], limit: int,
               need: int, mask: int) -> int:
    """Longest length <= limit whose last ``need`` blocks (all of them, if the
    length is shorter) are held by every group in ``mask``."""
    run = 0
    for i in range(limit - 1, -1, -1):
        if held.get(digests[i], 0) & mask == mask:
            run += 1
            if run == need:
                return i + need
        else:
            run = 0
    return run


def parse_load_metrics(text: str) -> dict[str, float]:
    """Pull KV usage, capacity, queue depth and running count from Prometheus text.

    If several series are present, use the highest load and smallest capacity.
    """
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        if line.startswith("vllm:cache_config_info{"):
            sample = _METRIC_SAMPLE.match(line)
            if sample:
                labels = dict(_METRIC_LABEL.findall(sample[2]))
                try:
                    capacity = int(labels.get("kv_cache_size_tokens", "0"))
                except ValueError:
                    continue
                if capacity > 0:
                    out["kv_cache_size_tokens"] = min(out.get("kv_cache_size_tokens", capacity), capacity)
            continue
        m = _METRIC_LINE.match(line)
        if not m:
            continue
        name, raw = m.group(1), m.group(2)
        try:
            value = float(raw)
        except ValueError:
            continue
        if value != value:  # NaN
            continue
        key = {"vllm:kv_cache_usage_perc": "kv_usage",
               "vllm:num_requests_waiting": "waiting",
               "vllm:num_requests_running": "running"}[name]
        if key == "kv_usage" and value > 1.5:  # reported as a percentage
            value /= 100.0
        out[key] = max(out.get(key, value), value)
    return out


def label_metric_source(line: str, rank: int) -> str:
    sample = _METRIC_SAMPLE.match(line)
    if sample is None:
        return line
    name, raw_labels, value = sample.groups()
    labels = list(_METRIC_LABEL.finditer(raw_labels or ""))
    if any(label[1] == "engine" for label in labels):
        return line
    tagged = [label[0] for label in labels if label[1] != "dsv41_rank"]
    tagged.append(f'dsv41_rank="{rank}"')
    return f"{name}{{{','.join(tagged)}}}{value}"


@dataclass
class Rank:
    index: int
    url: str
    active: int = 0
    healthy: bool = False  # set by the first /health probe
    # Token-level load, maintained by the router itself (instant, no scrape lag).
    inflight_tokens: int = 0     # prompt tokens of requests currently on this rank
    pending_prefill: int = 0     # uncached prompt tokens awaiting generation
    # Scraped from the rank's /metrics (None until the first successful scrape).
    kv_usage: float | None = None
    waiting: int | None = None
    kv_cache_size_tokens: float | None = None
    running: int | None = None
    sources: dict[str, float] = field(default_factory=dict)
    routes: Counter = field(default_factory=Counter)
    avoidances: int = 0
    load_ts: float = 0.0
    consecutive_queued: int = 0
    # Live prefix digest -> bit mask of the KV cache groups holding it.
    # Insertion-ordered (dict preserves order).
    digests: dict[bytes, int] = field(default_factory=dict)
    # digest -> {group bit: live block references}
    digest_counts: dict[bytes, dict[int, int]] = field(default_factory=dict)
    # (cache group, external block hash) -> (digest, live block references).
    block_refs: dict[tuple[int | None, bytes | int], tuple[bytes, int]] = field(default_factory=dict)
    # KV cache groups seen in events -> trailing blocks a hit needs from that
    # group, or None if it needs the whole prefix.
    groups: dict[int | None, int | None] = field(default_factory=dict)
    full_mask: int = 0                                           # groups needing the whole prefix
    window_masks: dict[int, int] = field(default_factory=dict)   # blocks needed -> groups
    evicted: int = 0   # digests dropped by the MAX_DIGESTS safety bound
    resets: int = 0    # AllBlocksCleared events (vLLM reset its prefix cache)

    @staticmethod
    def group_bit(group: int | None) -> int:
        return 1 if group is None else 2 << group

    def register_group(self, group: int | None, need: int | None = None) -> None:
        """Record what a prefix hit needs from a KV cache group."""
        if group in self.groups and self.groups[group] == need:
            return
        self.groups[group] = need
        self.full_mask = 0
        self.window_masks = {}
        for known, blocks in self.groups.items():
            if blocks is None:
                self.full_mask |= self.group_bit(known)
            else:
                self.window_masks[blocks] = self.window_masks.get(blocks, 0) | self.group_bit(known)

    def add_digest(self, digest: bytes, group: int | None = None) -> None:
        # The same block is published once per KV cache group, and may be held
        # several times within one. Count references per group.
        if group not in self.groups:
            self.register_group(group)
        bit = self.group_bit(group)
        counts = self.digest_counts.setdefault(digest, {})
        counts[bit] = counts.get(bit, 0) + 1
        new = digest not in self.digests
        self.digests[digest] = self.digests.get(digest, 0) | bit
        if new and len(self.digests) > MAX_DIGESTS:
            self._evict_oldest()

    def remove_digest(self, digest: bytes, count: int = 1, group: int | None = None) -> None:
        counts = self.digest_counts.get(digest)
        if counts is None:
            return
        bit = self.group_bit(group)
        remaining = counts.get(bit, 0) - count
        if remaining > 0:
            counts[bit] = remaining
            return
        counts.pop(bit, None)
        if counts:
            self.digests[digest] &= ~bit
            return
        del self.digest_counts[digest]
        self.digests.pop(digest, None)

    def digest_of(self, block_hash: bytes | int) -> bytes | None:
        """The digest a block hash was stored under, by whichever group holds
        it: vLLM gives a block the same hash in every KV cache group."""
        for group in self.groups:
            entry = self.block_refs.get((group, block_hash))
            if entry is not None:
                return entry[0]
        return None

    def store_block(self, group: int | None, block_hash: bytes | int, digest: bytes) -> bool:
        key = (group, block_hash)
        known, count = self.block_refs.get(key, (digest, 0))
        if known != digest:
            return False
        self.block_refs[key] = (digest, count + 1)
        self.add_digest(digest, group)
        return True

    def _evict_oldest(self) -> None:
        n = max(1, int(MAX_DIGESTS * EVICT_FRACTION))
        for digest in list(itertools.islice(self.digests, n)):
            del self.digests[digest]
            self.digest_counts.pop(digest, None)
        self.prune_block_refs()
        self.evicted += n
        logger.warning("rank %d: digest table over %d live entries, evicted %d oldest "
                       "(leaked BlockRemoved events?)", self.index, MAX_DIGESTS, n)

    def prune_block_refs(self) -> None:
        self.block_refs = {
            key: entry for key, entry in self.block_refs.items() if entry[0] in self.digests
        }

    def trim_block_refs(self) -> None:
        # Many groups or distinct hashes can refer to the same token digest.
        # Bound that table separately, even if the digest limit was never hit.
        limit = MAX_DIGESTS * 2
        if len(self.block_refs) <= limit:
            return
        n = max(1, int(limit * EVICT_FRACTION))
        for key in list(itertools.islice(self.block_refs, n)):
            digest, count = self.block_refs.pop(key)
            self.remove_digest(digest, count, key[0])
        logger.warning("rank %d: block reference table over %d entries, evicted %d oldest",
                       self.index, limit, n)

    def clear(self) -> None:
        self.digests.clear()
        self.digest_counts.clear()
        self.block_refs.clear()
        # vLLM may come back with a different layout; learn the groups again.
        self.groups.clear()
        self.full_mask = 0
        self.window_masks = {}

    def reset(self) -> None:
        """vLLM cleared its whole prefix cache (AllBlocksCleared)."""
        self.clear()
        self.resets += 1

    def matched_blocks(self, digests: list[bytes]) -> int:
        """Longest prefix, in blocks, that vLLM could reuse from this rank.

        vLLM takes the shortest hit over all KV cache groups. A group without a
        sliding window needs every block of the prefix. A sliding-window group
        needs only the blocks covering its window at the end of the prefix.
        """
        if not self.digests:
            return 0
        held = self.digests
        full = self.full_mask
        matched = len(digests)
        if full:
            matched = 0
            for digest in digests:
                if held.get(digest, 0) & full != full:
                    break
                matched += 1
        # Shortening for one window size can break another; repeat until all agree.
        while matched:
            before = matched
            for need, mask in self.window_masks.items():
                matched = window_hit(held, digests, matched, need, mask)
            if matched == before:
                break
        return matched

    def load_is_fresh(self, now: float) -> bool:
        return self.load_ts > 0 and now - self.load_ts <= LOAD_STALE_S

    def saturated(self, kv_high: float, now: float) -> bool:
        """Scraped load says new work would queue here (fresh data only)."""
        if not self.load_is_fresh(now):
            return False
        if self.waiting is not None and self.waiting > 0:
            return True
        return self.kv_usage is not None and self.kv_usage >= kv_high


@dataclass
class Decision:
    """Where a request goes, plus the load it adds to whichever rank serves it."""
    rank: int
    prompt_tokens: int = 0
    uncached: list[int] = field(default_factory=list)  # per rank

    reason: str = ""

    def bucket(self, idx: int) -> str:
        if self.reason:
            return self.reason
        estimate = self.uncached_for(idx)
        return "ge50k" if estimate >= 50000 else "4k_to_50k" if estimate >= 4096 else "lt4k"

    def uncached_for(self, idx: int) -> int:
        return self.uncached[idx] if idx < len(self.uncached) else 0


class SSEProgress:
    """Observe vLLM's one-data-line events. Never hold back the proxy stream."""

    def __init__(self):
        self.tail = bytearray()

    def feed(self, chunk: bytes) -> bool:
        if len(self.tail) + len(chunk) > 65536:
            return True  # unknown frame, fail open for accounting only
        self.tail.extend(chunk)
        start = 0
        while True:
            end = self.tail.find(b"\n", start)
            if end < 0:
                del self.tail[:start]
                return False
            line = self.tail[start:end].strip()
            start = end + 1
            if not line or line.startswith((b":", b"id:", b"event:", b"retry:")):
                continue
            if not line.startswith(b"data:"):
                return True
            data = line[5:].strip()
            if not data:
                continue
            try:
                event = json.loads(data)
                # Continuous usage can accompany the initial role frame.
                if event.get("error") or (event.get("usage") and not event.get("choices")):
                    return True
                for choice in event.get("choices", []):
                    delta = choice.get("delta") or {}
                    if choice.get("text") or choice.get("finish_reason") or any(
                        delta.get(k) for k in ("content", "reasoning", "reasoning_content",
                                               "tool_calls", "function_call", "refusal")
                    ):
                        return True
            except (ValueError, TypeError, AttributeError, RecursionError):
                return True  # includes [DONE] and non-JSON streams


class _Load:
    """Books one request's load on a rank; released exactly once."""

    __slots__ = ("rank", "tokens", "pending", "released")

    def __init__(self, rank: Rank, tokens: int, pending: int) -> None:
        self.rank = rank
        self.tokens = tokens
        self.pending = pending
        self.released = False
        rank.active += 1
        rank.inflight_tokens += tokens
        rank.pending_prefill += pending

    def first_byte(self) -> None:
        """Prefill is over once the engine produces output."""
        if self.pending:
            self.rank.pending_prefill -= self.pending
            self.pending = 0

    def release(self) -> None:
        if self.released:
            return
        self.released = True
        self.first_byte()
        self.rank.active -= 1
        self.rank.inflight_tokens -= self.tokens


class Router:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.drain_file = getattr(args, "drain_file", None)
        self.pool_ready = getattr(args, "pool_ready", None)
        self.generation = self._pool_generation()
        self.inflight = 0
        self.replay_tokens = getattr(args, "replay_tokens", 0)
        self.block_size = args.block_size
        self.ranks = [Rank(i, url.rstrip("/")) for i, url in enumerate(args.upstream)]
        if len(self.ranks) < 2:
            raise SystemExit("at least two --upstream endpoints are required")
        self.policy = getattr(args, "policy", "cost")
        if self.policy not in ("cost", "legacy"):
            raise SystemExit("--policy must be 'cost' or 'legacy'")
        self.kv_high = float(getattr(args, "kv_high", 0.90))
        self.sat_penalty = float(getattr(args, "sat_penalty", 32768))
        self.prefill_weight = float(getattr(args, "prefill_weight", 0.5))
        self.load_interval = float(getattr(args, "load_interval", 2.0))
        self.session: aiohttp.ClientSession | None = None
        self.zmq_ctx: zmq.asyncio.Context | None = None
        self.sticky: OrderedDict[bytes, tuple[int, float]] = OrderedDict()
        self.token_cache: OrderedDict[bytes, list[int]] = OrderedDict()
        self.token_cache_tokens = 0
        self._tok_rr = 0
        self._tasks: list[asyncio.Task] = []
        self._load_warned = False
        self.stats = {"requests": 0, "affinity_hits": 0, "fallback": 0, "events": 0,
                      "spills": 0, "sat_avoid": 0}

    async def start(self) -> None:
        connector = aiohttp.TCPConnector(
            limit=256, limit_per_host=128, keepalive_timeout=KEEPALIVE_TIMEOUT_S,
            enable_cleanup_closed=True, ttl_dns_cache=300,
        )
        self.session = aiohttp.ClientSession(
            connector=connector,
            timeout=aiohttp.ClientTimeout(total=None, sock_read=3600),
            trust_env=False,
            auto_decompress=False,
        )
        self.zmq_ctx = zmq.asyncio.Context.instance()
        for rank, endpoint in zip(self.ranks, self.args.kv_events or []):
            self._tasks.append(asyncio.create_task(
                self._kv_event_loop(rank, endpoint), name="kv-events-%d" % rank.index))
        self._tasks.append(asyncio.create_task(self._health_loop(), name="health"))
        if self.load_interval > 0:
            self._tasks.append(asyncio.create_task(self._load_loop(), name="load"))
        logger.info("routing policy=%s kv_high=%.2f sat_penalty=%d prefill_weight=%.2f "
                    "load_interval=%.1fs max_skew=%s",
                    self.policy, self.kv_high, self.sat_penalty, self.prefill_weight,
                    self.load_interval, getattr(self.args, "max_skew", 8))

    async def close(self) -> None:
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        self._tasks.clear()
        if self.session:
            await self.session.close()

    # ---- KV cache events -------------------------------------------------
    async def _kv_event_loop(self, rank: Rank, endpoint: str) -> None:
        assert self.zmq_ctx is not None
        while True:
            socket = self.zmq_ctx.socket(zmq.SUB)
            try:
                socket.setsockopt(zmq.SUBSCRIBE, b"")
                socket.setsockopt(zmq.RCVHWM, 100_000)
                socket.connect(endpoint)
                last_seq = None
                while True:
                    frames = await socket.recv_multipart()
                    if len(frames) != 3 or len(frames[1]) != 8:
                        raise ValueError("invalid KV event frames")
                    seq = int.from_bytes(frames[1], "big")
                    if last_seq is not None and seq != last_seq + 1:
                        rank.reset()
                        logger.warning("rank %d lost KV event continuity", rank.index)
                    last_seq = seq
                    batch = msgspec.msgpack.decode(frames[2])
                    if not isinstance(batch, (list, tuple)) or len(batch) < 2:
                        raise ValueError("invalid KV event batch")
                    for event in batch[1] or []:
                        self._handle_event(rank, event)
                        self.stats["events"] += 1
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                rank.reset()
                logger.warning("rank %d KV subscription failed: %s; reconnecting", rank.index, exc)
            finally:
                socket.close(linger=0)
            await asyncio.sleep(1)

    def _handle_event(self, rank: Rank, event: Any) -> None:
        if not isinstance(event, dict):
            return
        medium = event.get("medium")
        if medium is not None and str(medium).upper() not in ("GPU", "NPU"):
            return
        if str(event.get("locality")).upper() == "REMOTE":
            return

        kind = event.get("type")
        group = event.get("group_idx")
        if kind == "AllBlocksCleared":
            rank.reset()
            return
        if kind == "BlockRemoved":
            for block_hash in event.get("block_hashes") or []:
                key = (group, block_hash)
                entry = rank.block_refs.get(key)
                if entry is None:
                    continue
                digest, count = entry
                if count == 1:
                    del rank.block_refs[key]
                else:
                    rank.block_refs[key] = (digest, count - 1)
                rank.remove_digest(digest, group=group)
            return
        if kind != "BlockStored":
            return

        if (event.get("lora_name") or event.get("lora_id") is not None
                or any(event.get("extra_keys") or ())):
            return
        hashes = event.get("block_hashes") or []
        tokens = event.get("token_ids") or []
        block_size = int(event.get("block_size") or self.block_size)
        if block_size != self.block_size or len(tokens) % block_size:
            return  # e.g. a partial-block entry: it cannot match whole prompt blocks
        rank.register_group(group, window_blocks(event.get("kv_cache_spec_sliding_window"),
                                                 block_size))
        if not hashes:
            return
        chunks = len(tokens) // block_size
        if len(hashes) < chunks:
            # Blocks a sliding window skips are left out of block_hashes but not
            # out of token_ids, so this event does not say where each hash sits.
            # vLLM reports the full-history group first, so every kept hash
            # already has a digest. Unknown ones are ignored.
            for block_hash in hashes:
                digest = rank.digest_of(block_hash)
                if digest is not None:
                    rank.store_block(group, block_hash, digest)
        else:
            previous = b""
            parent = event.get("parent_block_hash")
            if parent is not None:
                # The parent may be a block this group itself skipped.
                previous = rank.digest_of(parent)
                if previous is None:
                    return
            for i, block_hash in enumerate(hashes[:chunks]):
                previous = block_digest(previous, tokens[i * block_size:(i + 1) * block_size])
                if not rank.store_block(group, block_hash, previous):
                    break
        rank.trim_block_refs()

    # ---- health / load ---------------------------------------------------
    async def _health_loop(self) -> None:
        while True:
            await asyncio.gather(*(self._check_health(rank) for rank in self.ranks))
            await asyncio.sleep(self.args.health_interval)

    async def _check_health(self, rank: Rank) -> None:
        assert self.session is not None
        was_healthy = rank.healthy
        try:
            async with self.session.get(rank.url + "/health", timeout=aiohttp.ClientTimeout(total=5)) as resp:
                rank.healthy = resp.status == 200
        except Exception:  # noqa: BLE001
            rank.healthy = False
        if was_healthy and not rank.healthy:
            rank.reset()
            rank.load_ts = 0.0

    async def _load_loop(self) -> None:
        while True:
            await asyncio.gather(*(self._poll_load(rank) for rank in self.ranks))
            await asyncio.sleep(self.load_interval)

    async def _poll_load(self, rank: Rank) -> None:
        """Scrape KV usage and queue depth; failures just leave the data to go stale."""
        assert self.session is not None
        try:
            async with self.session.get(rank.url + "/metrics",
                                        timeout=aiohttp.ClientTimeout(total=3)) as resp:
                if resp.status != 200:
                    return
                text = await resp.text()
        except Exception:  # noqa: BLE001
            return
        load = parse_load_metrics(text)
        if "kv_usage" not in load and "waiting" not in load:
            if not self._load_warned:
                self._load_warned = True
                logger.warning("rank %d /metrics has no vllm:kv_cache_usage_perc / "
                               "vllm:num_requests_waiting; load-based avoidance is inactive",
                               rank.index)
            return
        now = time.monotonic()
        if load.get("waiting", 0) > 0:
            rank.consecutive_queued = rank.consecutive_queued + 1 if rank.load_is_fresh(now) else 1
        else:
            rank.consecutive_queued = 0
        rank.running = load.get("running")
        rank.sources = {}
        for line in text.splitlines():
            if not line.startswith("vllm:prompt_tokens_by_source_total{"):
                continue
            sample = _METRIC_SAMPLE.match(line)
            if sample:
                source = dict(_METRIC_LABEL.findall(sample[2])).get("source")
                if source in ("local_compute", "local_cache_hit", "external_kv_transfer"):
                    try:
                        value = float(sample[3].split()[0])
                    except (ValueError, IndexError):
                        continue
                    if 0 <= value < float("inf"):
                        rank.sources[source] = rank.sources.get(source, 0) + value
        rank.kv_usage = load.get("kv_usage")
        rank.waiting = int(load["waiting"]) if "waiting" in load else None
        rank.kv_cache_size_tokens = load.get("kv_cache_size_tokens")
        rank.load_ts = now

    # ---- tokenization / routing -----------------------------------------
    def _tokenize_payload(self, body: dict[str, Any]) -> dict[str, Any] | None:
        # Token IDs alone do not identify salted, LoRA or multimodal KV.
        if any(body.get(k) is not None for k in (
                "cache_salt", "prompt_embeds", "extra_keys", "lora_request",
                "multi_modal_data")):
            return None
        if any(body.get(k) not in (None, {}) for k in ("mm_processor_kwargs", "media_io_kwargs")):
            return None
        if "messages" in body and not isinstance(body["messages"], list):
            return None
        for msg in body.get("messages") or ():
            if not isinstance(msg, dict):
                return None
            content = msg.get("content")
            if isinstance(content, list) and any(
                    not isinstance(part, dict) or part.get("type") != "text" for part in content):
                return None
        payload: dict[str, Any] = {}
        if body.get("model"):
            payload["model"] = body["model"]
        if "messages" in body:
            payload["messages"] = body["messages"]
            for key in ("tools", "chat_template", "chat_template_kwargs",
                        "continue_final_message", "add_generation_prompt",
                        "reasoning_effort", "response_format", "documents", "add_special_tokens"):
                if key in body:
                    payload[key] = body[key]
        elif "prompt" in body:
            payload["prompt"] = body["prompt"]
            if "add_special_tokens" in body:
                payload["add_special_tokens"] = body["add_special_tokens"]
        else:
            return None
        return payload

    @staticmethod
    def _body_key(payload: dict[str, Any]) -> bytes:
        canonical = json.dumps(payload, sort_keys=False, ensure_ascii=False,
                               separators=(",", ":")).encode()
        return hashlib.blake2b(canonical, digest_size=16).digest()

    def _tokenize_targets(self) -> list[Rank]:
        """Healthy ranks in round-robin order so /tokenize load is shared."""
        healthy = [r for r in self.ranks if r.healthy] or list(self.ranks)
        start = self._tok_rr % len(healthy)
        self._tok_rr += 1
        return healthy[start:] + healthy[:start]

    async def _tokenize(self, payload: dict[str, Any], headers: dict[str, str],
                        key: bytes | None = None) -> list[int] | None:
        if key is None:
            key = self._body_key(payload)
        cached = self.token_cache.get(key)
        if cached is not None:
            self.token_cache.move_to_end(key)
            return cached
        assert self.session is not None
        tokens = None
        for rank in self._tokenize_targets()[:2]:   # one failover attempt
            try:
                async with self.session.post(rank.url + "/tokenize", json=payload, headers=headers,
                                             timeout=aiohttp.ClientTimeout(total=30)) as resp:
                    if resp.status == 400:
                        return None
                    if resp.status != 200:
                        continue
                    tokens = await _read_tokens(resp)
            except Exception:  # noqa: BLE001
                continue
            break
        if tokens is None:
            return None
        # Never cache huge prompts: a Python list of 1M ints costs ~36 MB and
        # would quickly exhaust the router process.
        if len(tokens) <= MAX_CACHED_PROMPT_TOKENS:
            old = self.token_cache.pop(key, None)
            if old is not None:
                self.token_cache_tokens -= len(old)
            self.token_cache[key] = tokens
            self.token_cache_tokens += len(tokens)
            while (len(self.token_cache) > MAX_TOKEN_CACHE_ENTRIES
                   or self.token_cache_tokens > MAX_TOKEN_CACHE_TOKENS):
                _, old = self.token_cache.popitem(last=False)
                self.token_cache_tokens -= len(old)
        return tokens

    def _candidates(self) -> list[Rank]:
        return [r for r in self.ranks if r.healthy] or list(self.ranks)

    def _unknown(self, reason: str) -> Decision:
        if self.policy == "legacy":
            idx = min(self._candidates(), key=lambda r: (r.active, r.index)).index
            self.stats["fallback"] += 1
        else:
            # A zero match vector retains the skew guard, saturation and
            # outstanding prefill costs without inventing a prompt length.
            idx = self._choose_cost([0] * len(self.ranks), 0)
        return Decision(idx, reason=reason)

    def _choose_rank(self, body_key: bytes, matched: list[int], prompt_tokens: int = 0) -> int:
        if self.policy == "legacy":
            return self._choose_legacy(body_key, matched)
        return self._choose_cost(matched, prompt_tokens)

    def _choose_cost(self, matched: list[int], prompt_tokens: int) -> int:
        now = time.monotonic()
        candidates = self._candidates()
        min_active = min(rank.active for rank in candidates)
        candidates = [rank for rank in candidates if rank.active <= min_active + max(0, self.args.max_skew)]
        best = max(matched) if matched else 0
        # A match can never exceed the prompt; trust the larger of the two.
        total = max(prompt_tokens, best * self.block_size)

        def score(rank: Rank, with_saturation: bool) -> tuple[float, int, int]:
            uncached = max(total - matched[rank.index] * self.block_size, 0)
            s = uncached + self.prefill_weight * rank.pending_prefill
            if with_saturation and rank.saturated(self.kv_high, now):
                s += self.sat_penalty
            return (s, rank.active, rank.index)

        choice = min(candidates, key=lambda r: score(r, True))
        if (prompt_tokens > 0 and choice.load_is_fresh(now)
                and (choice.consecutive_queued >= 2 or
                     (choice.kv_usage is not None and choice.kv_usage >= self.kv_high))):
            # Charge the full input. Prefix affinity is only an estimate and
            # even reusable blocks need to stay resident during execution.
            alternatives = (
                rank for rank in candidates
                if rank is not choice and rank.healthy and rank.load_is_fresh(now)
                and rank.waiting == 0 and rank.kv_usage is not None
                and 0 <= rank.kv_usage < min(0.80, self.kv_high)
                and rank.kv_cache_size_tokens is not None
                and prompt_tokens <= (1 - rank.kv_usage) * rank.kv_cache_size_tokens
            )
            choice = min(alternatives, key=lambda r: score(r, True), default=choice)
        unpenalized = min(candidates, key=lambda r: score(r, False))
        if choice is not unpenalized:
            unpenalized.avoidances += 1
            self.stats["sat_avoid"] += 1
        if best > 0:
            if matched[choice.index] == best:
                self.stats["affinity_hits"] += 1
            else:
                self.stats["spills"] += 1
        else:
            self.stats["fallback"] += 1
        return choice.index

    def _choose_legacy(self, body_key: bytes, matched: list[int]) -> int:
        """Previous policy: longest prefix wins unless the request-count gap exceeds --max-skew."""
        best = max(matched) if matched else 0
        candidates = self._candidates()
        ranked = [r.index for r in candidates if matched[r.index] == best] if best > 0 else []
        if ranked:
            choice = min(ranked, key=lambda i: self.ranks[i].active)
            self.stats["affinity_hits"] += 1
        else:
            sticky = self.sticky.get(body_key)
            if sticky and self.ranks[sticky[0]].healthy:
                choice = sticky[0]
            else:
                choice = min(candidates, key=lambda r: r.active).index
                self.stats["fallback"] += 1
        # Avoid dumping a hot prefix onto one rank forever.
        other = min((r for r in candidates if r.index != choice),
                    key=lambda r: r.active, default=None)
        max_skew = getattr(self.args, "max_skew", 8)
        if other is not None and self.ranks[choice].active > other.active + max_skew:
            choice = other.index
            self.stats["fallback"] += 1
        self.sticky[body_key] = (choice, time.monotonic())
        self.sticky.move_to_end(body_key)
        while len(self.sticky) > MAX_STICKY:
            self.sticky.popitem(last=False)
        return choice

    async def route(self, request: web.Request, body: bytes) -> Decision:
        n = len(self.ranks)
        try:
            data = json.loads(body)
        except Exception:  # noqa: BLE001
            return self._unknown("invalid")
        if not isinstance(data, dict):
            return self._unknown("invalid")
        payload = self._tokenize_payload(data)
        if payload is None:
            return self._unknown("bypass")
        key = self._body_key(payload)
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP}
        tokens = await self._tokenize(payload, headers, key)
        if tokens is None:
            return self._unknown("tokenize_error")
        matched = [0] * n
        prompt_tokens = 0
        if tokens:
            prompt_tokens = len(tokens)
            try:
                digests = prefix_digests(tokens, self.block_size)
            except (TypeError, OverflowError, ValueError):
                self.token_cache.pop(key, None)
                self.token_cache_tokens = sum(map(len, self.token_cache.values()))
                return self._unknown("tokenize_error")
            # Replayed SWA groups are absent from the prefix event stream.
            # Still require all observed groups (including cacheable draft KV).
            rewind = (self.replay_tokens + self.block_size - 1) // self.block_size
            matched = [max(0, rank.matched_blocks(digests) - rewind) for rank in self.ranks]
        rank_index = self._choose_rank(key, matched, prompt_tokens)
        uncached = [max(prompt_tokens - m * self.block_size, 0) for m in matched]
        return Decision(rank_index, prompt_tokens, uncached, "short" if prompt_tokens < self.block_size else "")

    # ---- proxies ---------------------------------------------------------
    async def proxy(self, request: web.Request, forced_rank: int | None = None) -> web.StreamResponse:
        body = await request.read()
        if forced_rank is not None:
            decision = Decision(forced_rank)
        elif request.path in COMPLETION_PATHS and request.method == "POST":
            decision = await self.route(request, body)
        else:
            decision = Decision(0)
        headers = [(k, v) for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP]
        order = [decision.rank] + [r.index for r in self.ranks if r.index != decision.rank]
        read_only = request.method in {"GET", "HEAD", "OPTIONS"}
        last_error: Exception | None = None
        for idx in order:
            rank = self.ranks[idx]
            if not rank.healthy and len(order) > 1:
                continue
            self.stats["requests"] += 1
            if request.path in COMPLETION_PATHS and request.method == "POST":
                rank.routes[decision.bucket(idx)] += 1
            for attempt in (0, 1):
                load = _Load(rank, decision.prompt_tokens, decision.uncached_for(idx))
                try:
                    return await self._forward(request, body, rank, headers, load)
                except aiohttp.ClientConnectorError as exc:
                    last_error = exc
                    break
                except STALE_CONNECTION_ERRORS as exc:
                    if not read_only:
                        logger.warning("upstream rank %d disconnected before headers: %s", idx, exc)
                        return web.Response(status=502, text="upstream disconnected before response")
                    last_error = exc
                    if attempt == 0:
                        logger.warning("upstream rank %d stale connection (%s); retrying same rank",
                                       idx, exc)
                        continue
                    logger.warning("upstream rank %d failed: %s", idx, exc)
                    break
                except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                    if not read_only:
                        logger.warning("upstream rank %d failed before headers: %s", idx, exc)
                        return web.Response(status=504 if isinstance(exc, asyncio.TimeoutError) else 502,
                                            text="upstream failed before response")
                    last_error = exc
                    logger.warning("upstream rank %d failed: %s", idx, exc)
                    break
                finally:
                    load.release()
        return web.Response(status=502, text="all upstreams failed: %s" % last_error)

    async def _forward(self, request: web.Request, body: bytes, rank: Rank,
                       headers: list[tuple[str, str]], load: _Load) -> web.StreamResponse:
        """Proxy one request.

        After the response starts, errors end the stream locally.
        """
        assert self.session is not None
        url = rank.url + request.rel_url.raw_path_qs
        upstream = await self.session.request(
            request.method, url, headers=headers, data=body if body else None,
            allow_redirects=request.method in {"GET", "HEAD", "OPTIONS"},
        )
        out = web.StreamResponse(status=upstream.status, reason=upstream.reason)
        for key, value in upstream.headers.items():
            if key.lower() not in HOP_BY_HOP:
                out.headers[key] = value
        progress = None
        if upstream.content_type == "text/event-stream":
            if load.pending and not upstream.headers.get("Content-Encoding"):
                progress = SSEProgress()
            out.headers.setdefault("Cache-Control", "no-cache")
        try:
            await out.prepare(request)
        except ConnectionResetError:
            # The client is already gone; do not replay the request on another rank.
            upstream.close()
            return out
        try:
            async for chunk in upstream.content.iter_any():
                if load.pending and (progress is None or progress.feed(chunk)):
                    load.first_byte()
                    progress = None
                await out.write(chunk)
        except ConnectionResetError:
            pass  # client went away; closing upstream below aborts the request
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            logger.warning("upstream rank %d dropped mid-stream: %s", rank.index, exc)
        finally:
            upstream.close()
        try:
            await out.write_eof()
        except Exception:  # noqa: BLE001
            pass
        return out

    def _pool_generation(self):
        if self.pool_ready:
            try:
                st = os.stat(self.pool_ready)
                return st.st_dev, st.st_ino, st.st_mtime_ns
            except OSError:
                return None
        return None

    def pool_matches(self) -> bool:
        # Never silently switch live workers to a replacement pool.
        return not self.pool_ready or (
            self.generation is not None and self.generation == self._pool_generation())

    def draining(self) -> bool:
        return bool(self.drain_file and os.path.exists(self.drain_file)) or not self.pool_matches()

    async def handle(self, request: web.Request) -> web.StreamResponse:
        if request.path == "/router/drained":
            return web.Response(status=200 if self.draining() and not self.inflight else 503)
        if request.path in ("/health", "/router/ready"):
            # The supervisor needs to check upstream readiness before lifting
            # the admission barrier. Public health stays red while drained.
            healthy = self.pool_matches() and all(rank.healthy for rank in self.ranks)
            if request.path == "/health":
                healthy = healthy and not self.draining()
            return web.Response(status=200 if healthy else 503,
                                text="ok" if healthy else "not ready")
        if request.path == "/router/stats":
            if self.args.stats_token:
                auth = request.headers.get("Authorization", "")
                if auth != "Bearer %s" % self.args.stats_token:
                    return web.Response(status=401, text="unauthorized")
            return web.json_response(self.stats_snapshot())
        if request.path == "/metrics":
            return await self._aggregate_metrics()
        if self.draining():
            return web.Response(status=503, text="draining")
        # Count before the first await, including body reads and tokenization.
        self.inflight += 1
        try:
            return await self.proxy(request)
        finally:
            self.inflight -= 1

    def stats_snapshot(self) -> dict[str, Any]:
        return {
            "draining": self.draining(),
            "replay_tokens": self.replay_tokens,
            "policy": self.policy,
            "ranks": [{"url": r.url, "active": r.active, "healthy": r.healthy,
                       "cached_prefix_digests": len(r.digests),
                       "full_groups": sum(1 for need in r.groups.values() if need is None),
                       "window_groups": sum(1 for need in r.groups.values() if need is not None),
                       "inflight_tokens": r.inflight_tokens,
                       "pending_prefill": r.pending_prefill,
                       "running": r.running, "prompt_tokens_by_source": r.sources,
                       "load_fresh": r.load_is_fresh(time.monotonic()),
                       "routes": dict(r.routes), "sat_avoid": r.avoidances, "resets": r.resets,
                       "kv_usage": r.kv_usage, "waiting": r.waiting,
                       "kv_cache_size_tokens": r.kv_cache_size_tokens} for r in self.ranks],
            "digest_evicted": sum(r.evicted for r in self.ranks),
            "digest_resets": sum(r.resets for r in self.ranks),
            **self.stats,
        }

    async def _aggregate_metrics(self) -> web.Response:
        assert self.session is not None
        texts: list[tuple[int, str]] = []
        for rank in self.ranks:
            try:
                async with self.session.get(rank.url + "/metrics",
                                            timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    if resp.status == 200:
                        texts.append((rank.index, await resp.text()))
            except Exception:  # noqa: BLE001
                pass
        if not texts:
            return web.Response(status=503, text="metrics unavailable")
        seen_meta: set[str] = set()
        lines: list[str] = []
        for rank, text in texts:
            for line in text.splitlines():
                if line.startswith("# HELP") or line.startswith("# TYPE"):
                    if line in seen_meta:
                        continue
                    seen_meta.add(line)
                lines.append(label_metric_source(line, rank))
        return web.Response(text="\n".join(lines) + "\n", content_type="text/plain")


def build_app(router: Router) -> web.Application:
    async def startup(app: web.Application) -> None:
        await router.start()

    async def cleanup(app: web.Application) -> None:
        await router.close()

    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.on_startup.append(startup)
    app.on_cleanup.append(cleanup)
    app.router.add_route("*", "/{tail:.*}", router.handle)
    return app


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drain-file")
    parser.add_argument("--pool-ready")
    parser.add_argument("--replay-tokens", type=int, default=0)
    parser.add_argument("--listen", type=int, default=8021)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--upstream", action="append", required=True,
                        help="vLLM rank endpoint, repeat for each rank")
    parser.add_argument("--kv-events", action="append", default=[],
                        help="ZMQ KV event endpoint per rank, same order as --upstream")
    parser.add_argument("--model", default=os.environ.get("DSV41_SERVED_NAME", ""))
    parser.add_argument("--policy", choices=("cost", "legacy"),
                        default=os.environ.get("DSV41_ROUTER_POLICY", "cost"),
                        help="cost: token-level score (cached prefix, prefill backlog, KV saturation); "
                             "legacy: longest prefix unless the active-request gap exceeds --max-skew")
    parser.add_argument("--kv-high", type=float,
                        default=float(os.environ.get("DSV41_ROUTER_KV_HIGH", "0.90")),
                        help="cost policy: a rank at or above this KV usage (0-1) counts as saturated")
    parser.add_argument("--sat-penalty", type=float,
                        default=float(os.environ.get("DSV41_ROUTER_SAT_PENALTY", "32768")),
                        help="cost policy: tokens added to the score of a saturated or queueing rank")
    parser.add_argument("--prefill-weight", type=float,
                        default=float(os.environ.get("DSV41_ROUTER_PREFILL_WEIGHT", "0.5")),
                        help="cost policy: weight of prompt tokens already queued for prefill on a rank")
    parser.add_argument("--load-interval", type=float,
                        default=float(os.environ.get("DSV41_ROUTER_LOAD_INTERVAL", "2.0")),
                        help="seconds between /metrics scrapes of each rank (0 disables)")
    parser.add_argument("--max-skew", type=int, default=8,
                        help="maximum active-request skew")
    parser.add_argument("--block-size", type=int, default=128,
                        help="KV cache block size; must match vLLM --block-size")
    parser.add_argument("--stats-token", default=None,
                        help="require this bearer token for /router/stats "
                             "(default: $DSV41_ROUTER_STATS_TOKEN or $DSV41_API_KEY)")
    parser.add_argument("--health-interval", type=float, default=5.0)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    args.stats_token = (args.stats_token
                        or os.environ.get("DSV41_ROUTER_STATS_TOKEN")
                        or os.environ.get("DSV41_API_KEY"))

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(message)s")
    logger.info("router listening on %s:%d, upstreams=%s, kv_events=%s",
                args.host, args.listen, args.upstream, args.kv_events)
    router = Router(args)
    web.run_app(build_app(router), host=args.host, port=args.listen, access_log=None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
