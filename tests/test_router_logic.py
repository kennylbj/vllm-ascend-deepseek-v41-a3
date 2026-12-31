#!/usr/bin/env python3
"""Unit tests for the prefix/KV-aware router (no network required).

Run:
    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import pathlib
import random
import sys
import time
import unittest
from types import SimpleNamespace

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "lib"))

try:
    import msgspec
    import prefix_router
except ImportError as exc:  # pragma: no cover - optional host dependencies
    raise unittest.SkipTest(f"router dependencies unavailable: {exc}") from exc


def make_router(policy: str = "cost", max_skew: int = 8, **extra) -> "prefix_router.Router":
    args = SimpleNamespace(
        upstream=["http://127.0.0.1:18022", "http://127.0.0.1:18023"],
        block_size=128,
        max_skew=max_skew,
        policy=policy,
        **extra,
    )
    router = prefix_router.Router(args)
    for rank in router.ranks:
        rank.healthy = True
    return router


def toks(seed: int, n_blocks: int, block: int = 128) -> list:
    return [(seed * 1_000_003 + i * 7919) % 120_000 + 10 for i in range(n_blocks * block)]


def chain_hashes(tokens: list, block: int, tag: bytes = b"t") -> list:
    """Stand-in for vLLM's chained, opaque external block hashes."""
    out, prev = [], b""
    for i in range(len(tokens) // block):
        prev = hashlib.sha256(prev + tag + repr(tokens[i * block:(i + 1) * block]).encode()).digest()
        out.append(prev)
    return out


class DigestTest(unittest.TestCase):
    def test_internal_json_tokens_match_legacy_and_keep_prefixes(self):
        class Response:
            content_type = "application/json"
            charset = "utf-8"

            async def read(self):
                return self.body

            async def json(self):
                return json.loads(self.body)

        resp = Response()
        rng = random.Random(192)
        for size in (0, 1, 127, 128, 129, 4096, 102400, 150000, 272289, 425984):
            tokens = rng.choices(range(129280), k=size)
            resp.body = json.dumps(dict(tokens=tokens, extra="工具调用"), ensure_ascii=False).encode()
            actual = asyncio.run(prefix_router._read_tokens(resp))
            self.assertEqual(actual, json.loads(resp.body)["tokens"])
            self.assertEqual(prefix_router.prefix_digests(actual, 128), prefix_router.prefix_digests(tokens, 128))
        for charset in (None, "iso-8859-1"):
            resp.charset = charset
            resp.body = b'{"tokens":[0,4294967295]}'
            self.assertEqual(asyncio.run(prefix_router._read_tokens(resp)), [0, 4294967295])
            for resp.body in (b'{', b'{}', b'{"tokens":[true]}', b'{"tokens":[-1]}', b'{"tokens":[4294967296]}'):
                with self.assertRaises((ValueError, msgspec.DecodeError)):
                    asyncio.run(prefix_router._read_tokens(resp))

    def test_block_boundaries(self) -> None:
        tokens = list(range(128 * 3))
        digests = prefix_router.prefix_digests(tokens, 128)
        self.assertEqual(len(digests), 3)
        self.assertEqual(len(set(digests)), 3)
        # Changing a token before the last block must change that block and all
        # following digests, but not earlier ones.
        changed = tokens.copy()
        changed[0] = 999
        changed_digests = prefix_router.prefix_digests(changed, 128)
        self.assertNotEqual(digests[0], changed_digests[0])
        self.assertNotEqual(digests[1], changed_digests[1])

    def test_short_prompt_has_no_full_block(self) -> None:
        self.assertEqual(prefix_router.prefix_digests([1, 2, 3], 128), [])


class RankTest(unittest.TestCase):
    def test_longest_prefix_stops_at_first_miss(self) -> None:
        rank = prefix_router.Rank(0, "http://127.0.0.1:1")
        digests = [b"a", b"b", b"c"]
        for d in digests:
            rank.add_digest(d)
        self.assertEqual(rank.matched_blocks(digests), 3)
        self.assertEqual(rank.matched_blocks([b"a", b"x", b"c"]), 1)

    def test_references_are_counted_per_group(self) -> None:
        rank = prefix_router.Rank(0, "http://127.0.0.1:1")
        digest = b"x" * 16
        # vLLM publishes the same block once per KV-cache group.
        rank.add_digest(digest, 0)
        rank.add_digest(digest, 0)              # two physical blocks, same content
        rank.add_digest(digest, 1)
        rank.remove_digest(digest, group=0)
        self.assertEqual(rank.matched_blocks([digest]), 1)
        rank.remove_digest(digest, group=0)
        self.assertIn(digest, rank.digests)                  # group 1 still holds it
        self.assertEqual(rank.matched_blocks([digest]), 0)   # but group 0 needs it too
        rank.remove_digest(digest, group=1)
        self.assertNotIn(digest, rank.digests)
        self.assertEqual(rank.digest_counts, {})

    def test_churn_does_not_wipe_live_prefix(self) -> None:
        """Regression: the bound used to count cumulative inserts, so ~200k
        store/evict cycles wiped a rank even with only 40 live digests."""
        old = prefix_router.MAX_DIGESTS
        prefix_router.MAX_DIGESTS = 100
        try:
            rank = prefix_router.Rank(0, "http://127.0.0.1:1")
            live = [b"live-%03d" % i for i in range(40)]
            for d in live:
                rank.add_digest(d)
            for i in range(5_000):          # 50x the bound in cumulative inserts
                d = b"churn-%05d" % i
                rank.add_digest(d)
                rank.remove_digest(d)
            self.assertEqual(rank.evicted, 0)
            self.assertEqual(rank.matched_blocks(live), 40)
        finally:
            prefix_router.MAX_DIGESTS = old

    def test_overflow_evicts_oldest_not_everything(self) -> None:
        old = prefix_router.MAX_DIGESTS
        prefix_router.MAX_DIGESTS = 100
        try:
            rank = prefix_router.Rank(0, "http://127.0.0.1:1")
            for i in range(101):            # one over the bound
                rank.add_digest(b"d-%03d" % i)
            self.assertEqual(rank.evicted, 10)
            self.assertEqual(len(rank.digests), 91)
            self.assertNotIn(b"d-000", rank.digests)   # oldest gone
            self.assertIn(b"d-100", rank.digests)      # newest kept
            self.assertEqual(rank.resets, 0)
        finally:
            prefix_router.MAX_DIGESTS = old

    def test_all_blocks_cleared_counts_reset(self) -> None:
        router = make_router()
        rank = router.ranks[0]
        rank.add_digest(b"a")
        router._handle_event(rank, {"type": "AllBlocksCleared"})
        self.assertEqual(len(rank.digests), 0)
        self.assertEqual(rank.resets, 1)

    def test_prune_block_refs_drops_dead_entries(self) -> None:
        rank = prefix_router.Rank(0, "http://127.0.0.1:1")
        rank.add_digest(b"keep")
        rank.block_refs = {(0, b"h1"): (b"keep", 1), (1, b"h2"): (b"gone", 1)}
        rank.prune_block_refs()
        self.assertEqual(rank.block_refs, {(0, b"h1"): (b"keep", 1)})

    def test_saturated_needs_fresh_data(self) -> None:
        rank = prefix_router.Rank(0, "http://127.0.0.1:1")
        now = time.monotonic()
        self.assertFalse(rank.saturated(0.9, now))                 # never scraped
        rank.kv_usage, rank.waiting, rank.load_ts = 0.5, 0, now
        self.assertFalse(rank.saturated(0.9, now))
        rank.waiting = 2
        self.assertTrue(rank.saturated(0.9, now))                  # queueing
        rank.waiting, rank.kv_usage = 0, 0.95
        self.assertTrue(rank.saturated(0.9, now))                  # KV nearly full
        rank.load_ts = now - prefix_router.LOAD_STALE_S - 1
        self.assertFalse(rank.saturated(0.9, now))                 # stale -> ignored


class HybridHitRuleTest(unittest.TestCase):
    """A hit is the shortest over all KV cache groups: full-history groups need
    the whole prefix, sliding-window groups only the tail ending at the hit."""

    D = [b"d%02d" % i for i in range(12)]

    def rank(self, full, windows) -> "prefix_router.Rank":
        """``windows`` maps group -> (blocks its window needs, blocks it holds)."""
        rank = prefix_router.Rank(0, "http://127.0.0.1:1")
        rank.register_group(0)
        for i in full:
            rank.add_digest(self.D[i], 0)
        for group, (need, held) in windows.items():
            rank.register_group(group, need)
            for i in held:
                rank.add_digest(self.D[i], group)
        return rank

    def test_window_blocks_follows_vllm(self) -> None:
        for window, need in ((None, None), (1, 1), (128, 1), (129, 1), (130, 2), (512, 4)):
            self.assertEqual(prefix_router.window_blocks(window, 128), need, window)

    def test_window_group_needs_only_the_tail_ending_at_the_hit(self) -> None:
        self.assertEqual(self.rank(range(12), {2: (2, [4, 5])}).matched_blocks(self.D), 6)

    def test_without_a_complete_tail_only_the_run_from_the_start_counts(self) -> None:
        self.assertEqual(self.rank(range(12), {2: (4, [0, 1, 6, 7])}).matched_blocks(self.D), 2)

    def test_full_group_still_needs_every_block(self) -> None:
        self.assertEqual(self.rank([0, 1, 2, 4, 5], {2: (1, [1, 5])}).matched_blocks(self.D), 2)

    def test_different_window_sizes_agree_on_one_length(self) -> None:
        rank = self.rank(range(12), {2: (1, [2, 5, 8]), 3: (2, [4, 5, 9, 10])})
        self.assertEqual(rank.matched_blocks(self.D), 6)

    def test_union_of_groups_is_not_a_hit(self) -> None:
        """Regression: the full group holds 12 blocks but the window group only
        has state ending at block 6; the router used to predict 12."""
        rank = self.rank(range(12), {2: (1, [5])})
        self.assertEqual(rank.matched_blocks(self.D), 6)
        rank.remove_digest(self.D[5], group=2)
        self.assertEqual(rank.matched_blocks(self.D), 0)


class LoadAccountingTest(unittest.TestCase):
    def test_load_lifecycle(self) -> None:
        rank = prefix_router.Rank(0, "http://127.0.0.1:1")
        load = prefix_router._Load(rank, tokens=80_000, pending=30_000)
        self.assertEqual((rank.active, rank.inflight_tokens, rank.pending_prefill), (1, 80_000, 30_000))
        load.first_byte()                       # prefill finished
        self.assertEqual((rank.inflight_tokens, rank.pending_prefill), (80_000, 0))
        load.first_byte()                       # idempotent
        load.release()
        load.release()                          # idempotent
        self.assertEqual((rank.active, rank.inflight_tokens, rank.pending_prefill), (0, 0, 0))

    def test_release_without_first_byte_returns_pending(self) -> None:
        rank = prefix_router.Rank(0, "http://127.0.0.1:1")
        prefix_router._Load(rank, tokens=10, pending=7).release()
        self.assertEqual((rank.active, rank.inflight_tokens, rank.pending_prefill), (0, 0, 0))


class LoadMetricsParseTest(unittest.TestCase):
    SAMPLE = "\n".join([
        '# HELP vllm:kv_cache_usage_perc KV-cache usage.',
        'vllm:num_requests_running{engine="0",model_name="dsv41"} 9.0',
        'vllm:num_requests_waiting{engine="0",model_name="dsv41"} 3.0',
        'vllm:num_requests_waiting_by_reason{engine="0",model_name="dsv41",reason="capacity"} 3.0',
        'vllm:kv_cache_usage_perc{engine="0",model_name="dsv41"} 0.872',
        'vllm:prefix_cache_hits_total{engine="0",model_name="dsv41"} 5.2e+07',
    ])

    def test_parses_exact_names_only(self) -> None:
        got = prefix_router.parse_load_metrics(self.SAMPLE)
        self.assertEqual(got, {"running": 9.0, "waiting": 3.0, "kv_usage": 0.872})

    def test_percentage_is_normalised(self) -> None:
        got = prefix_router.parse_load_metrics('vllm:kv_cache_usage_perc{engine="0"} 87.2')
        self.assertAlmostEqual(got["kv_usage"], 0.872)

    def test_missing_metrics_give_empty(self) -> None:
        self.assertEqual(prefix_router.parse_load_metrics("foo 1\nbar{a=\"b\"} 2"), {})


class CostPolicyTest(unittest.TestCase):
    PROMPT = 80_000

    def setUp(self) -> None:
        self.router = make_router("cost")
        self.now = time.monotonic()

    def saturate(self, idx: int, waiting: int = 3, kv: float = 0.9) -> None:
        r = self.router.ranks[idx]
        r.waiting, r.kv_usage, r.load_ts = waiting, kv, time.monotonic()

    def test_prefers_longest_prefix(self) -> None:
        self.assertEqual(self.router._choose_rank(b"k", [3, 1], 3 * 128), 0)
        self.assertEqual(self.router.stats["affinity_hits"], 1)

    def test_tie_uses_least_active(self) -> None:
        self.router.ranks[0].active = 4
        self.router.ranks[1].active = 1
        self.assertEqual(self.router._choose_rank(b"k", [2, 2], self.PROMPT), 1)

    def test_cost_skew_limits_hot_prefix(self) -> None:
        self.router.ranks[0].active = 8
        self.assertEqual(self.router._choose_rank(b"k", [3, 0], 484), 0)
        self.router.ranks[0].active += 1
        self.assertEqual(self.router._choose_rank(b"k", [3, 0], 484), 1)

    def test_cold_request_avoids_saturated_rank(self) -> None:
        self.saturate(0)
        self.assertEqual(self.router._choose_rank(b"k", [0, 0], self.PROMPT), 1)
        self.assertEqual(self.router.stats["sat_avoid"], 1)
        self.assertEqual(self.router.stats["fallback"], 1)

    def test_strong_match_survives_saturation(self) -> None:
        # With only a hot-rank scrape, the old soft penalty still applies.
        self.saturate(0)
        matched = [600, 0]          # 76,800 of 80,000 tokens cached on rank 0
        self.assertEqual(self.router._choose_rank(b"k", matched, self.PROMPT), 0)

    def test_high_watermark_uses_confirmed_headroom(self) -> None:
        self.saturate(0, waiting=0, kv=0.96)
        self.saturate(1, waiting=0, kv=0.50)
        self.router.ranks[1].kv_cache_size_tokens = 1_000_000
        self.assertEqual(self.router._choose_rank(b"k", [600, 0], self.PROMPT), 1)
        self.assertEqual(self.router.stats["sat_avoid"], 1)

    def test_high_watermark_falls_back_without_confirmed_headroom(self) -> None:
        for attrs in ({"kv_cache_size_tokens": 100_000}, {"load_ts": self.now - 11},
                      {"waiting": None}, {"waiting": 1}, {"kv_usage": 0.80}):
            with self.subTest(**attrs):
                self.saturate(0, kv=0.96)
                self.saturate(1, waiting=0, kv=0.50)
                rank = self.router.ranks[1]
                rank.kv_cache_size_tokens = 1_000_000
                for name, value in attrs.items():
                    setattr(rank, name, value)
                self.assertEqual(self.router._choose_rank(b"k", [600, 0], self.PROMPT), 0)

    def test_weak_match_loses_to_saturation(self) -> None:
        self.saturate(0)
        matched = [100, 0]          # 12,800 tokens cached: less than the saturation penalty
        self.assertEqual(self.router._choose_rank(b"k", matched, self.PROMPT), 1)
        self.assertEqual(self.router.stats["spills"], 1)

    def test_prefill_backlog_moves_cold_requests(self) -> None:
        self.router.ranks[0].pending_prefill = 200_000
        self.assertEqual(self.router._choose_rank(b"k", [0, 0], self.PROMPT), 1)

    def test_prefill_backlog_does_not_beat_a_big_match(self) -> None:
        self.router.ranks[0].pending_prefill = 30_000
        self.assertEqual(self.router._choose_rank(b"k", [600, 0], self.PROMPT), 0)

    def test_stale_load_data_is_ignored(self) -> None:
        self.saturate(0)
        self.router.ranks[0].load_ts = time.monotonic() - prefix_router.LOAD_STALE_S - 1
        self.assertEqual(self.router._choose_rank(b"k", [0, 0], self.PROMPT), 0)

    def test_unknown_prompt_length_still_decides(self) -> None:
        self.saturate(0)
        self.assertEqual(self.router._choose_rank(b"k", [0, 0], 0), 1)

    def test_unhealthy_best_rank_does_not_raise(self) -> None:
        """Regression: min() over an empty list -> HTTP 500 when the rank holding
        the prefix was marked unhealthy."""
        self.router.ranks[0].healthy = False
        self.assertEqual(self.router._choose_rank(b"k", [5, 0], 5 * 128 + 10), 1)

    def test_all_unhealthy_falls_back_to_all_ranks(self) -> None:
        for r in self.router.ranks:
            r.healthy = False
        self.assertIn(self.router._choose_rank(b"k", [0, 0], self.PROMPT), (0, 1))

    def test_concurrent_cold_requests_alternate_via_backlog(self) -> None:
        """A burst of cold requests must spread out even before any scrape lands."""
        picks = []
        for _ in range(6):
            idx = self.router._choose_rank(b"k", [0, 0], 40_000)
            picks.append(idx)
            self.router.ranks[idx].pending_prefill += 40_000
        self.assertEqual(sorted(set(picks)), [0, 1])
        self.assertLessEqual(abs(picks.count(0) - picks.count(1)), 1)


class LegacyPolicyTest(unittest.TestCase):
    def test_prefers_longest_prefix(self) -> None:
        self.assertEqual(make_router("legacy")._choose_rank(b"key", [3, 1]), 0)

    def test_tie_uses_least_active(self) -> None:
        router = make_router("legacy")
        router.ranks[0].active = 4
        router.ranks[1].active = 1
        self.assertEqual(router._choose_rank(b"key", [2, 2]), 1)

    def test_skew_breaks_sticky_affinity(self) -> None:
        router = make_router("legacy", max_skew=2)
        router.ranks[0].active = 10
        router.ranks[1].active = 0
        self.assertEqual(router._choose_rank(b"key", [3, 0]), 1)

    def test_unhealthy_best_rank_does_not_raise(self) -> None:
        router = make_router("legacy")
        router.ranks[0].healthy = False
        self.assertEqual(router._choose_rank(b"key", [5, 0]), 1)


class TokenizePayloadTest(unittest.TestCase):
    def test_tokenize_payload_excludes_sampling_fields(self) -> None:
        router = make_router()
        body = {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function"}],
            "max_tokens": 32,
            "temperature": 0,
        }
        payload = router._tokenize_payload(body)
        assert payload is not None
        self.assertEqual(payload["messages"], body["messages"])
        self.assertEqual(payload["tools"], body["tools"])
        self.assertNotIn("max_tokens", payload)
        self.assertNotIn("temperature", payload)

    def test_reasoning_effort_reaches_the_chat_template(self) -> None:
        router = make_router()
        body = {"messages": [], "reasoning_effort": "low",
                "response_format": {"type": "json_object"}, "documents": [{"a": "b"}],
                "chat_template_kwargs": {"reasoning_effort": 10, "enable_thinking": False}}
        self.assertEqual(router._tokenize_payload(body), body)
        self.assertNotEqual(router._body_key({"a": 1, "b": 2}), router._body_key({"b": 2, "a": 1}))
        self.assertIsNone(router._tokenize_payload(dict(body, cache_salt="private")))
        self.assertIsNone(router._tokenize_payload({"messages": [
            {"role": "user", "content": [{"type": "image_url"}]}]}))

    def test_without_request_level_effort_template_kwargs_pass_through(self) -> None:
        router = make_router()
        for extra in ({}, {"reasoning_effort": None}):
            body = dict(extra, messages=[])
            self.assertNotIn("chat_template_kwargs", router._tokenize_payload(body))
            body["chat_template_kwargs"] = {"reasoning_effort": 10}
            self.assertEqual(router._tokenize_payload(body)["chat_template_kwargs"],
                             {"reasoning_effort": 10})

    def test_tokenize_targets_rotate_over_healthy_ranks(self) -> None:
        router = make_router()
        first = [router._tokenize_targets()[0].index for _ in range(4)]
        self.assertEqual(first, [0, 1, 0, 1])
        router.ranks[0].healthy = False
        self.assertEqual({router._tokenize_targets()[0].index for _ in range(4)}, {1})


# ---- KV event wire format + bookkeeping ---------------------------------------
class BlockStored(msgspec.Struct, omit_defaults=True, gc=False, tag=True):
    block_hashes: list
    parent_block_hash: object
    token_ids: list
    block_size: int
    lora_id: object = None
    medium: object = None
    lora_name: object = None
    group_idx: object = None
    extra_keys: object = None
    locality: object = None
    kv_cache_spec_kind: object = None
    kv_cache_spec_sliding_window: object = None


class BlockRemoved(msgspec.Struct, omit_defaults=True, gc=False, tag=True):
    block_hashes: list
    medium: object = None
    group_idx: object = None


class AllBlocksCleared(msgspec.Struct, omit_defaults=True, gc=False, tag=True):
    pass


class _Batch(msgspec.Struct, array_like=True, omit_defaults=True, gc=False):
    ts: float
    events: list
    data_parallel_rank: object = None


def wire(events: list) -> list:
    """Encode like vLLM's ZMQ publisher, decode like Router._kv_event_loop."""
    payload = msgspec.msgpack.Encoder().encode(_Batch(ts=0.0, events=events, data_parallel_rank=0))
    return msgspec.msgpack.decode(payload)[1]


class KvEventTest(unittest.TestCase):
    BS = 128

    def feed(self, router, rank_idx, events) -> None:
        for ev in wire(events):
            router._handle_event(router.ranks[rank_idx], ev)

    def test_external_events_do_not_affect_local_affinity(self) -> None:
        router = make_router()
        tokens = toks(1, 1)
        hashes = chain_hashes(tokens, self.BS)
        probe = prefix_router.prefix_digests(tokens)
        self.feed(router, 0, [BlockStored(hashes, None, tokens, self.BS, extra_keys=[("salt",)]),
                              BlockStored(hashes, None, tokens, self.BS, locality="REMOTE"),
                              BlockStored(hashes, None, tokens, self.BS, medium="cpu")])
        self.assertEqual(router.ranks[0].matched_blocks(probe), 0)
        self.feed(router, 0, [
            BlockStored(hashes, None, tokens, self.BS, medium="GPU", group_idx=0),
            BlockRemoved(hashes, medium="CPU", group_idx=0),
        ])
        self.assertEqual(router.ranks[0].matched_blocks(probe), 1)
        self.feed(router, 0, [BlockRemoved(hashes, medium="GPU", group_idx=0)])
        self.assertEqual(router.ranks[0].matched_blocks(probe), 0)

    def test_group_removal_consumes_only_its_own_references(self) -> None:
        router = make_router()
        tokens = toks(1, 1)
        hashes = chain_hashes(tokens, self.BS)
        probe = prefix_router.prefix_digests(tokens)
        self.feed(router, 0, [
            BlockStored(hashes, None, tokens, self.BS, group_idx=0),
            BlockStored(hashes, None, tokens, self.BS, group_idx=0),
            BlockStored(hashes, None, tokens, self.BS, group_idx=1),
        ])
        rank = router.ranks[0]
        self.feed(router, 0, [BlockRemoved(hashes, group_idx=0)])
        self.assertEqual(rank.matched_blocks(probe), 1)   # group 0 holds one more reference
        self.feed(router, 0, [BlockRemoved(hashes, group_idx=0)])
        self.assertEqual(rank.matched_blocks(probe), 0)   # group 0 lost it: vLLM would miss
        self.feed(router, 0, [BlockRemoved(hashes, group_idx=0)])
        self.assertEqual(len(rank.digests), 1)            # nothing taken from group 1
        self.feed(router, 0, [BlockRemoved(hashes, group_idx=1)])
        self.assertEqual(len(rank.digests), 0)

    def test_missing_parent_does_not_turn_a_middle_block_into_a_prefix(self) -> None:
        router = make_router()
        tokens = toks(1, 2)
        hashes = chain_hashes(tokens, self.BS)
        self.feed(router, 0, [BlockStored(hashes[1:], hashes[0], tokens[self.BS:],
                                          self.BS, group_idx=0)])
        probe = prefix_router.prefix_digests(tokens[self.BS:])
        self.assertEqual(router.ranks[0].matched_blocks(probe), 0)

    def test_wire_format_is_tagged_dict_and_matches(self) -> None:
        router = make_router()
        n = 12
        t = toks(1, n)
        h = chain_hashes(t, self.BS)
        evs = wire([BlockStored(block_hashes=h, parent_block_hash=None, token_ids=t,
                                block_size=self.BS, group_idx=0)])
        self.assertIsInstance(evs[0], dict)
        self.assertEqual(evs[0]["type"], "BlockStored")
        self.feed(router, 0, [BlockStored(block_hashes=h, parent_block_hash=None, token_ids=t,
                                          block_size=self.BS, group_idx=0)])
        probe = prefix_router.prefix_digests(t + [9] * 10, self.BS)
        self.assertEqual(router.ranks[0].matched_blocks(probe), n)
        self.assertEqual(router.ranks[1].matched_blocks(probe), 0)

    def window_event(self, hashes, tokens, kept, group=2, window=256):
        """A sliding-window group's BlockStored as vLLM builds it when blocks are
        skipped: block_hashes lists the kept blocks only, token_ids covers the
        whole range, and the parent is the block before the range."""
        return BlockStored([hashes[i] for i in kept], None, tokens, self.BS, group_idx=group,
                           kv_cache_spec_kind="sliding_window_mla",
                           kv_cache_spec_sliding_window=window)

    def test_skipped_blocks_are_filed_at_their_own_positions(self) -> None:
        """Regression: the kept tail hashes were paired with the first chunks."""
        router = make_router()
        rank = router.ranks[0]
        t = toks(1, 20)
        h = chain_hashes(t, self.BS)
        probe = prefix_router.prefix_digests(t)
        self.feed(router, 0, [BlockStored(h, None, t, self.BS, group_idx=0),
                              self.window_event(h, t, [18, 19])])
        self.assertEqual(rank.block_refs[(2, h[18])][0], probe[18])
        self.assertEqual(rank.block_refs[(2, h[19])][0], probe[19])
        self.assertEqual(rank.matched_blocks(probe), 20)
        self.assertEqual(rank.matched_blocks(probe[:19]), 0)     # no window ends at block 19
        self.feed(router, 0, [BlockRemoved(h, group_idx=0)])     # full history evicted
        self.assertEqual(rank.matched_blocks(probe), 0)

    def test_event_whose_parent_the_group_skipped_is_kept(self) -> None:
        router = make_router()
        t = toks(1, 8)
        h = chain_hashes(t, self.BS)
        half = 4 * self.BS
        self.feed(router, 0, [
            BlockStored(h[:4], None, t[:half], self.BS, group_idx=0),
            self.window_event(h, t[:half], [0], window=128),
            BlockStored(h[4:], h[3], t[half:], self.BS, group_idx=0),
            # Every block of this range is kept, but the parent never was.
            BlockStored(h[4:], h[3], t[half:], self.BS, group_idx=2,
                        kv_cache_spec_sliding_window=128),
        ])
        self.assertEqual(router.ranks[0].matched_blocks(prefix_router.prefix_digests(t)), 8)

    def test_skipped_block_event_with_unknown_positions_is_ignored(self) -> None:
        """E.g. the router restarted and never saw the full-history blocks."""
        router = make_router()
        t = toks(1, 8)
        h = chain_hashes(t, self.BS)
        self.feed(router, 0, [self.window_event(h, t, [6, 7])])
        self.assertEqual(len(router.ranks[0].digests), 0)

    def test_group_that_kept_nothing_is_still_required(self) -> None:
        router = make_router()
        t = toks(1, 8)
        h = chain_hashes(t, self.BS)
        self.feed(router, 0, [BlockStored(h, None, t, self.BS, group_idx=0),
                              self.window_event(h, t, [])])
        self.assertEqual(router.ranks[0].matched_blocks(prefix_router.prefix_digests(t)), 0)

    def test_reset_forgets_the_group_layout(self) -> None:
        """vLLM may restart with another layout; a stale group must not block
        every later hit."""
        router = make_router()
        t = toks(1, 4)
        h = chain_hashes(t, self.BS)
        self.feed(router, 0, [BlockStored(h, None, t, self.BS, group_idx=0),
                              self.window_event(h, t, [3]), AllBlocksCleared(),
                              BlockStored(h, None, t, self.BS, group_idx=0)])
        self.assertEqual(router.ranks[0].matched_blocks(prefix_router.prefix_digests(t)), 4)

    def test_partial_block_entry_is_ignored(self) -> None:
        router = make_router()
        t = toks(1, 1)
        self.feed(router, 0, [BlockStored(chain_hashes(t, 64)[:1], None, t[:64], 64, group_idx=5)])
        self.assertEqual((len(router.ranks[0].digests), router.ranks[0].groups), (0, {}))

    def test_hybrid_groups_fuzz_matches_oracle(self) -> None:
        """The production shape: one full-history group, eleven sliding-window
        groups, chunked prefill, blocks skipped by the window, per-group eviction
        under pressure. The oracle applies vLLM's hit rule by brute force."""
        rng = random.Random(7)
        window = {g: 257 for g in range(2, 12)}       # needs 2 trailing blocks
        window[12] = 512                              # needs 4
        need = {g: prefix_router.window_blocks(w, self.BS) for g, w in window.items()}
        router = make_router()
        rank = router.ranks[0]
        physical = []        # one entry per physical (group, hash) block
        refs = {}            # (group, hash) -> physical blocks
        reqs = []
        shared = toks(1, 6)
        checks = mismatches = partial = 0

        def evict(i: int) -> None:
            group, hh = physical[i]
            physical[i] = physical[-1]
            physical.pop()
            self.feed(router, 0, [BlockRemoved(block_hashes=[hh], group_idx=group)])
            refs[(group, hh)] -= 1
            if not refs[(group, hh)]:
                del refs[(group, hh)]

        def oracle(h: list) -> int:
            for length in range(len(h), 0, -1):
                if (all((0, hh) in refs for hh in h[:length])
                        and all((g, hh) in refs for g, n in need.items()
                                for hh in h[max(0, length - n):length])):
                    return length
            return 0

        for step in range(400):
            if rng.random() < 0.4 or not reqs:
                tail = toks(1000 + step, rng.randint(1, 8))
                t = shared + tail if rng.random() < 0.6 else tail
                h = chain_hashes(t, self.BS, b"R")
                reqs.append((t, h))
                i = 0
                while i < len(h):
                    j = min(len(h), i + rng.randint(1, 5))       # chunked prefill
                    for group in [0] + sorted(window):           # vLLM reports in group order
                        kept = [k for k in range(i, j) if group == 0 or rng.random() < 0.9]
                        self.feed(router, 0, [BlockStored(
                            block_hashes=[h[k] for k in kept],
                            parent_block_hash=(h[i - 1] if i else None),
                            token_ids=t[i * self.BS:j * self.BS], block_size=self.BS,
                            group_idx=group, kv_cache_spec_sliding_window=window.get(group))])
                        for k in kept:
                            physical.append((group, h[k]))
                            refs[(group, h[k])] = refs.get((group, h[k]), 0) + 1
                    i = j
            elif physical:
                evict(rng.randrange(len(physical)))
            while len(physical) > 2500:                          # pool capacity
                evict(rng.randrange(len(physical)))
            if step % 5 == 0:
                for t, h in rng.sample(reqs, min(4, len(reqs))) + reqs[-2:]:
                    truth = oracle(h)
                    checks += 1
                    partial += 0 < truth < len(h)
                    mismatches += rank.matched_blocks(
                        prefix_router.prefix_digests(t + [3], self.BS)) != truth
        self.assertGreater(checks, 300)
        self.assertGreater(partial, 30)                          # the rule is really exercised
        self.assertEqual(mismatches, 0)
        self.assertEqual(len(rank.digests), len({hh for _, hh in refs}))   # no leaked digests
        self.assertEqual(len(rank.block_refs), len(refs))


if __name__ == "__main__":
    unittest.main()
