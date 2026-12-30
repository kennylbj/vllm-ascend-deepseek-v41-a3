#!/usr/bin/env python3
"""End-to-end tests of the router's proxy path against in-process fake vLLM ranks.

No vLLM / NPU / network needed - only aiohttp, pyzmq and msgspec (skipped if absent).

Run:
    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import asyncio
import pathlib
import tempfile
import sys
import unittest
from types import SimpleNamespace

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "lib"))

try:
    import aiohttp
    import msgspec
    import zmq.asyncio
    from aiohttp import web
    import prefix_router
except ImportError as exc:  # pragma: no cover - optional host dependencies
    raise unittest.SkipTest(f"router dependencies unavailable: {exc}") from exc


class FakeRank:
    """Minimal stand-in for one vLLM API server (/health /metrics /tokenize /v1/completions)."""

    def __init__(self, tokens: int = 1000, waiting: int = 0, kv: float = 0.2) -> None:
        self.tokens = tokens
        self.waiting = waiting
        self.kv = kv
        self.index = 0
        self.extra_metrics = ""
        self.metrics_status = 200
        self.completions = 0
        self.tokenize_bodies: list = []
        self.first_token_delay = 0.0
        self.stream_gates = None
        self.preamble = b""
        self.token_status = 200
        self.close_next = 0          # drop the connection before answering, N times
        self.midstream_close = False  # send one chunk, then drop the connection
        self.runner: web.AppRunner | None = None
        self.url = ""

    async def start(self) -> None:
        app = web.Application()
        app.router.add_get("/health", self._health)
        app.router.add_get("/metrics", self._metrics)
        app.router.add_post("/tokenize", self._tokenize)
        app.router.add_post("/v1/completions", self._completions)
        app.router.add_post("/v1/chat/completions", self._completions)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.url = "http://127.0.0.1:%d" % self.runner.addresses[0][1]

    async def stop(self) -> None:
        if self.runner:
            await self.runner.cleanup()

    async def _health(self, request):
        return web.Response(text="ok")

    async def _metrics(self, request):
        text = (
            f'vllm:num_requests_waiting{{engine="{self.index}"}} {float(self.waiting)}\n'
            f'vllm:kv_cache_usage_perc{{engine="{self.index}"}} {self.kv}\n'
            f'vllm:cache_config_info{{engine="{self.index}",kv_cache_size_tokens="1000000"}} 1\n'
        )
        return web.Response(text=text + self.extra_metrics, status=self.metrics_status,
                            content_type="text/plain")

    async def _tokenize(self, request):
        self.tokenize_bodies.append(await request.json())
        return web.json_response({"tokens": list(range(self.tokens)), "count": self.tokens}, status=self.token_status)

    async def _completions(self, request):
        self.completions += 1
        body = await request.json()
        if self.close_next > 0:
            self.close_next -= 1
            request.transport.close()
            return web.Response(status=500)
        if body.get("stream", True):
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            if self.preamble:
                await resp.write(self.preamble)
            if self.stream_gates:
                await asyncio.wait_for(self.stream_gates[0].wait(), 10)
            await asyncio.sleep(self.first_token_delay)
            await resp.write(b"data: first\n\n")
            if self.midstream_close:
                request.transport.close()
                return resp
            if self.stream_gates:
                await asyncio.wait_for(self.stream_gates[1].wait(), 10)
            else:
                await asyncio.sleep(0.05)
            await resp.write(b"data: [DONE]\n\n")
            return resp
        await asyncio.sleep(self.first_token_delay)
        return web.json_response({"ok": True})


class Harness:
    def __init__(self, ranks: list, **router_args) -> None:
        self.ranks = ranks
        self.router_args = router_args
        self.runner: web.AppRunner | None = None
        self.router: prefix_router.Router | None = None
        self.base = ""

    async def __aenter__(self) -> "Harness":
        for index, r in enumerate(self.ranks):
            r.index = index
            await r.start()
        args = SimpleNamespace(
            upstream=[r.url for r in self.ranks], kv_events=[], block_size=128, max_skew=8,
            health_interval=0.1, stats_token=None, model="m", policy="cost",
            kv_high=0.90, sat_penalty=32768, prefill_weight=0.5, load_interval=0.1,
        )
        for k, v in self.router_args.items():
            setattr(args, k, v)
        self.router = prefix_router.Router(args)
        self.runner = web.AppRunner(prefix_router.build_app(self.router))
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", 0).start()
        self.base = "http://127.0.0.1:%d" % self.runner.addresses[0][1]
        for _ in range(100):                        # wait for health + first load scrape
            if all(r.healthy and r.load_ts for r in self.router.ranks):
                break
            await asyncio.sleep(0.05)
        return self

    async def __aexit__(self, *exc) -> None:
        if self.runner:
            await self.runner.cleanup()
        for r in self.ranks:
            await r.stop()

    async def stats(self) -> dict:
        async with aiohttp.ClientSession() as s:
            async with s.get(self.base + "/router/stats") as resp:
                return await resp.json()


def run(coro) -> None:
    asyncio.run(coro)


BODY = {"model": "m", "prompt": "hello", "max_tokens": 8, "stream": True}


class ProxyTest(unittest.TestCase):
    def test_dp4_routes_by_kv_events_and_fails_over(self) -> None:
        async def go() -> None:
            ranks = [FakeRank(tokens=512) for _ in range(4)]
            publishers = []
            endpoints = []
            try:
                for _ in ranks:
                    publisher = zmq.asyncio.Context.instance().socket(zmq.XPUB)
                    publishers.append(publisher)
                    port = publisher.bind_to_random_port("tcp://127.0.0.1")
                    endpoints.append(f"tcp://127.0.0.1:{port}")
                async with Harness(ranks, kv_events=endpoints) as h:
                    for index, publisher in enumerate(publishers):
                        # Wait for the subscription before sending any cache events.
                        self.assertEqual(await asyncio.wait_for(publisher.recv(), 5), b"\x01")
                        blocks = index + 1
                        event = {
                            "type": "BlockStored", "block_hashes": list(range(blocks)),
                            "token_ids": list(range(blocks * 128)), "block_size": 128,
                            "group_idx": 0, "medium": "NPU",
                        }
                        await publisher.send_multipart([
                            b"kv-events", b"\x00" * 8,
                            msgspec.msgpack.encode([0.0, [event], index]),
                        ])
                    for _ in range(100):
                        stats = await h.stats()
                        if stats["events"] == 4:
                            break
                        await asyncio.sleep(0.01)
                    self.assertEqual([r["cached_prefix_digests"] for r in stats["ranks"]], [1, 2, 3, 4])

                    async with aiohttp.ClientSession() as session:
                        async with session.post(h.base + "/v1/completions", json=BODY) as response:
                            self.assertEqual(response.status, 200)
                            self.assertIn(b"data: [DONE]", await response.read())
                        self.assertEqual([r.completions for r in ranks], [0, 0, 0, 1])

                        h.router.ranks[3].url = "http://127.0.0.1:0"
                        async with session.post(h.base + "/v1/completions", json=BODY) as response:
                            self.assertEqual(response.status, 200)
                            self.assertIn(b"data: [DONE]", await response.read())
                        self.assertEqual([r.completions for r in ranks], [1, 0, 0, 1])
            finally:
                for publisher in publishers:
                    publisher.close(linger=0)
        run(go())

    def test_metrics_distinguishes_unlabelled_series_by_source(self) -> None:
        async def go() -> None:
            a, b = FakeRank(), FakeRank()
            a.extra_metrics = b.extra_metrics = (
                '# HELP http_request_duration_seconds Request duration.\n'
                '# TYPE http_request_duration_seconds histogram\n'
                'http_request_duration_seconds_bucket{handler="/tokenize",le="0.5"} 3\n'
                'http_request_duration_seconds_sum{handler="/tokenize"} 1.1\n'
                'http_request_duration_seconds_count{handler="/tokenize"} 3\n'
                'process_cpu_seconds_total 21\n'
                'python_gc_objects_collected_total{generation="0"} 5\n'
                'vllm:tool_call_parser_invocations_total{mode="streaming"} 10\n'
                'http_requests_total{handler="/path/},engine=\\"fake\\""} 7 1234\n'
            )
            async with Harness([a, b]) as h:
                async with aiohttp.ClientSession() as s:
                    async with s.get(h.base + "/metrics") as resp:
                        self.assertEqual(resp.status, 200)
                        lines = (await resp.text()).splitlines()
                    self.assertEqual(lines.count('# TYPE http_request_duration_seconds histogram'), 1)
                    self.assertEqual(lines.count('# HELP http_request_duration_seconds Request duration.'), 1)
                    self.assertEqual(len([line for line in lines if line.startswith('process_cpu_seconds_total')]), 2)
                    for rank in ("0", "1"):
                        label = f'dsv41_rank="{rank}"'
                        for sample in (
                            f'http_request_duration_seconds_bucket{{handler="/tokenize",le="0.5",{label}}} 3',
                            f'http_request_duration_seconds_sum{{handler="/tokenize",{label}}} 1.1',
                            f'http_request_duration_seconds_count{{handler="/tokenize",{label}}} 3',
                            f'process_cpu_seconds_total{{{label}}} 21',
                            f'python_gc_objects_collected_total{{generation="0",{label}}} 5',
                            f'vllm:tool_call_parser_invocations_total{{mode="streaming",{label}}} 10',
                            f'vllm:kv_cache_usage_perc{{engine="{rank}"}} 0.2',
                            f'http_requests_total{{handler="/path/}},engine=\\"fake\\"",{label}}} 7 1234',
                        ):
                            self.assertEqual(lines.count(sample), 1, sample)
                    a.metrics_status = 503
                    async with s.get(h.base + "/metrics") as resp:
                        self.assertEqual(resp.status, 200)
                        body = await resp.text()
                        self.assertIn('process_cpu_seconds_total{dsv41_rank="1"} 21', body)
                        self.assertNotIn('dsv41_rank="0"', body)
                    b.metrics_status = 503
                    async with s.get(h.base + "/metrics") as resp:
                        self.assertEqual(resp.status, 503)
        run(go())

    def test_drain_tracks_stream_and_pool_generation(self):
        async def go(directory):
            drain = directory / "drain"
            ready = directory / "ready"
            ready.write_text("pool1")
            a, b = FakeRank(), FakeRank()
            a.stream_gates = (asyncio.Event(), asyncio.Event())
            a.stream_gates[0].set()
            async with Harness([a, b], drain_file=drain, pool_ready=ready) as h:
                async with aiohttp.ClientSession() as s:
                    async with s.post(h.base + "/v1/completions", json=BODY) as resp:
                        self.assertIn(b"first", await resp.content.readany())
                        drain.touch()
                        async with s.get(h.base + "/router/ready") as check:
                            self.assertEqual(check.status, 200)
                        for path in ("/health", "/router/drained"):
                            async with s.get(h.base + path) as check:
                                self.assertEqual(check.status, 503)
                        async with s.post(h.base + "/v1/completions", json=BODY) as refused:
                            self.assertEqual(refused.status, 503)
                        self.assertEqual(a.completions + b.completions, 1)
                        a.stream_gates[1].set()
                        self.assertIn(b"[DONE]", await resp.read())
                    async with s.get(h.base + "/router/drained") as check:
                        self.assertEqual(check.status, 200)
                    drain.unlink()
                    self.assertFalse(h.router.draining())
                    ready.rename(directory / "old")
                    self.assertTrue(h.router.draining())
                    ready.write_text("pool2")
                    self.assertTrue(h.router.draining())
                    async with s.get(h.base + "/router/ready") as check:
                        self.assertEqual(check.status, 503)
        with tempfile.TemporaryDirectory() as tmp:
            run(go(pathlib.Path(tmp)))

    def test_replay_debits_one_window(self):
        async def go():
            async with Harness([FakeRank(tokens=512), FakeRank(tokens=512)], replay_tokens=128) as h:
                from unittest.mock import Mock
                for rank in h.router.ranks:
                    rank.matched_blocks = Mock(return_value=3)
                decision = await h.router.route(SimpleNamespace(headers={}), b'{"prompt":"foo"}')
                self.assertEqual(decision.uncached_for(0), 256)
                self.assertEqual((await h.stats())["replay_tokens"], 128)
        run(go())

    def test_load_is_booked_until_first_byte_then_released(self) -> None:
        async def go() -> None:
            a, b = FakeRank(tokens=1000), FakeRank(tokens=1000)
            # Hold each phase until the client has observed the accounting.
            a.stream_gates = (asyncio.Event(), asyncio.Event())
            async with Harness([a, b]) as h:
                async with aiohttp.ClientSession() as s:
                    async with s.post(h.base + "/v1/completions", json=BODY) as resp:
                        self.assertEqual(resp.status, 200)
                        st = await h.stats()                      # headers sent, no token yet
                        r0 = st["ranks"][0]
                        self.assertEqual((r0["active"], r0["inflight_tokens"], r0["pending_prefill"]),
                                         (1, 1000, 1000))
                        a.stream_gates[0].set()
                        await resp.content.readany()              # first body bytes
                        r0 = (await h.stats())["ranks"][0]
                        self.assertEqual((r0["inflight_tokens"], r0["pending_prefill"]), (1000, 0))
                        a.stream_gates[1].set()
                        await resp.read()
                await asyncio.sleep(0.1)
                r0 = (await h.stats())["ranks"][0]
                self.assertEqual((r0["active"], r0["inflight_tokens"], r0["pending_prefill"]), (0, 0, 0))
        run(go())

    def test_cold_request_avoids_queueing_rank_from_scraped_metrics(self) -> None:
        async def go() -> None:
            a, b = FakeRank(waiting=3, kv=0.95), FakeRank(waiting=0, kv=0.30)
            async with Harness([a, b]) as h:
                async with aiohttp.ClientSession() as s:
                    async with s.post(h.base + "/v1/completions", json=BODY) as resp:
                        await resp.read()
                st = await h.stats()
                self.assertEqual((a.completions, b.completions), (0, 1))
                self.assertEqual(st["sat_avoid"], 1)
                self.assertEqual(st["ranks"][0]["waiting"], 3)
                self.assertAlmostEqual(st["ranks"][0]["kv_usage"], 0.95)
                self.assertEqual(st["policy"], "cost")
        run(go())

    def test_routes_hot_prefix_to_rank_with_scraped_kv_headroom(self) -> None:
        async def go() -> None:
            a = FakeRank(tokens=80_000, waiting=2, kv=0.96)
            b = FakeRank(tokens=80_000, waiting=0, kv=0.40)
            async with Harness([a, b]) as h:
                h.router._handle_event(h.router.ranks[0], {
                    "type": "BlockStored", "block_hashes": list(range(600)),
                    "token_ids": list(range(600 * 128)), "block_size": 128,
                    "group_idx": 0, "medium": "GPU",
                })
                async with aiohttp.ClientSession() as s:
                    async with s.post(h.base + "/v1/completions", json=BODY) as resp:
                        self.assertEqual(resp.status, 200)
                        await resp.read()
                self.assertEqual((a.completions, b.completions), (0, 1))
                stats = await h.stats()
                self.assertEqual((stats["spills"], stats["sat_avoid"]), (1, 1))
        run(go())

    def test_disconnect_before_headers_does_not_replay(self) -> None:
        async def go() -> None:
            a, b = FakeRank(), FakeRank()
            a.close_next = 1                       # first attempt: connection dropped
            async with Harness([a, b]) as h:
                async with aiohttp.ClientSession() as s:
                    async with s.post(h.base + "/v1/completions", json=BODY) as resp:
                        self.assertEqual(resp.status, 502)
                        await resp.read()
                self.assertEqual(a.completions, 1)
                self.assertEqual(b.completions, 0)  # prefix-holding rank kept; no re-prefill elsewhere
        run(go())

    def test_failure_after_response_started_is_not_replayed(self) -> None:
        async def go() -> None:
            a, b = FakeRank(), FakeRank()
            a.midstream_close = True
            async with Harness([a, b]) as h:
                async with aiohttp.ClientSession() as s:
                    try:
                        async with s.post(h.base + "/v1/completions", json=BODY) as resp:
                            await resp.read()
                    except aiohttp.ClientError:
                        pass                       # a truncated stream is acceptable
                await asyncio.sleep(0.2)
                self.assertEqual(a.completions, 1)
                self.assertEqual(b.completions, 0)  # no second generation elsewhere
                r0 = (await h.stats())["ranks"][0]
                self.assertEqual((r0["active"], r0["inflight_tokens"], r0["pending_prefill"]), (0, 0, 0))
        run(go())

    def test_client_leaving_does_not_trigger_a_second_generation(self) -> None:
        """Regression: after the client timed out, the failed response write was
        treated as an upstream error and the request was re-run on the other rank."""
        async def go() -> None:
            a, b = FakeRank(), FakeRank()
            a.first_token_delay = 0.8
            async with Harness([a, b]) as h:
                async with aiohttp.ClientSession() as s:
                    try:
                        async with s.post(h.base + "/v1/completions",
                                          json=dict(BODY, stream=False),
                                          timeout=aiohttp.ClientTimeout(total=0.3)) as resp:
                            await resp.read()
                    except asyncio.TimeoutError:
                        pass
                await asyncio.sleep(1.5)           # let the upstream answer into the void
                self.assertEqual(a.completions, 1)
                self.assertEqual(b.completions, 0)
                st = await h.stats()
                self.assertEqual([(r["active"], r["inflight_tokens"], r["pending_prefill"])
                                  for r in st["ranks"]], [(0, 0, 0), (0, 0, 0)])
        run(go())

    def test_chat_reasoning_effort_is_sent_to_tokenize(self) -> None:
        async def go() -> None:
            ranks = [FakeRank(), FakeRank()]
            body = {"model": "m", "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": "low", "stream": True}
            async with Harness(ranks) as h:
                async with aiohttp.ClientSession() as s:
                    async with s.post(h.base + "/v1/chat/completions", json=body) as resp:
                        self.assertEqual(resp.status, 200)
                        await resp.read()
            sent = ranks[0].tokenize_bodies + ranks[1].tokenize_bodies
            self.assertEqual([b["reasoning_effort"] for b in sent], ["low"])
            self.assertNotIn("chat_template_kwargs", sent[0])
        run(go())

    def test_stats_expose_new_fields(self) -> None:
        async def go() -> None:
            async with Harness([FakeRank(), FakeRank()]) as h:
                st = await h.stats()
                for key in ("policy", "spills", "sat_avoid", "digest_evicted", "digest_resets",
                            "requests", "affinity_hits", "fallback", "events"):
                    self.assertIn(key, st)
                for key in ("inflight_tokens", "pending_prefill", "kv_usage", "waiting",
                            "cached_prefix_digests", "full_groups", "window_groups"):
                    self.assertIn(key, st["ranks"][0])
        run(go())


class ProductionPathTest(unittest.TestCase):
    def test_empty_mm_retains_long_affinity_but_salt_and_media_avoid_backlog(self):
        async def go():
            ranks = [FakeRank(tokens=70100) for _ in range(4)]
            ranks[1].extra_metrics = (
                'vllm:num_requests_running{engine="1"} 7\n'
                'vllm:prompt_tokens_by_source_total{engine="1",source="local_compute"} 54321\n')
            async with Harness(ranks) as h, aiohttp.ClientSession() as client:
                router = h.router
                for digest in prefix_router.prefix_digests(list(range(70100))):
                    router.ranks[1].add_digest(digest)
                router.ranks[1].active = 3
                url = h.base + "/v1/chat/completions"
                body = dict(messages=[dict(role="user", content="text")], stream=False)
                async def send(**kwargs):
                    async with client.post(url, json=dict(body, **kwargs)) as r:
                        self.assertEqual(r.status, 200)
                        await r.read()
                await send(mm_processor_kwargs={}, media_io_kwargs={})
                self.assertEqual(ranks[1].completions, 1)
                router.ranks[0].pending_prefill = 70000
                ranks[2].waiting = 1
                await router._poll_load(router.ranks[2])
                for data in (dict(cache_salt="private"), dict(mm_processor_kwargs={"x": 1}),
                             dict(media_io_kwargs=False), dict(lora_request={}), dict(extra_keys=[]),
                             dict(prompt_embeds="x"), dict(messages=[dict(content=[dict(type="image_url")])])):
                    await send(**data)
                self.assertEqual(sum(len(r.tokenize_bodies) for r in ranks), 1)
                for r in ranks:
                    r.token_status = 400
                await send()
                self.assertEqual(ranks[3].completions, 8)
                stats = await h.stats()
                self.assertEqual(stats["ranks"][3]["routes"], {"bypass": 7, "tokenize_error": 1})
                self.assertEqual(stats["ranks"][1]["running"], 7)
                self.assertEqual(stats["ranks"][1]["prompt_tokens_by_source"], {"local_compute": 54321})
        run(go())

    def test_role_is_forwarded_without_releasing_long_prefill(self):
        async def go():
            ranks = [FakeRank(tokens=50100) for _ in range(4)]
            first, end = asyncio.Event(), asyncio.Event()
            ranks[0].stream_gates = (first, end)
            preamble = b': ping\r\n\r\ndata: {"choices":[{"delta":{"role":"assistant","content":""}}]}\n\n'
            ranks[0].preamble = preamble
            async with Harness(ranks) as h, aiohttp.ClientSession() as client:
                async with client.post(h.base + "/v1/completions", json=BODY) as resp:
                    try:
                        self.assertEqual(await resp.content.readexactly(len(preamble)), preamble)
                        self.assertEqual(h.router.ranks[0].pending_prefill, 50100)
                        first.set()
                        self.assertEqual(await resp.content.readline(), b"data: first\n")
                        self.assertEqual(h.router.ranks[0].pending_prefill, 0)
                    finally:
                        first.set()
                        end.set()
                    await resp.read()
                self.assertEqual((await h.stats())["ranks"][0]["routes"], {"ge50k": 1})
        run(go())

    def test_sse_split_and_fallback(self):
        self.assertFalse(prefix_router.SSEProgress().feed(
            b'data: {"usage":{"completion_tokens":0},"choices":[{"delta":{"role":"assistant"}}]}\n'))
        for field in ("content", "reasoning", "reasoning_content", "tool_calls", "function_call"):
            probe = prefix_router.SSEProgress()
            data = b'data: {"choices":[{"delta":{"' + field.encode() + b'":"x"}}]}\r\n'
            for byte in data[:-2]:
                self.assertFalse(probe.feed(bytes([byte])))
            self.assertTrue(probe.feed(data[-2:]))
        for data in (b'data: {"choices":[{"text":"1"}]}\n', b'data: [DONE]\n',
                     b'data: bad\n', b'x' * 65537):
            self.assertTrue(prefix_router.SSEProgress().feed(data))


    def test_digests_match_original_native_blocks(self):
        for n in (0, 127, 128, 129, 70100, 110311, 425984):
            tokens = [i % 130000 for i in range(n)]
            last = b""
            expected = []
            for i in range(0, n - 127, 128):
                last = prefix_router.block_digest(last, tokens[i:i + 128])
                expected.append(last)
            self.assertEqual(prefix_router.prefix_digests(tokens), expected)


if __name__ == "__main__":
    unittest.main()
