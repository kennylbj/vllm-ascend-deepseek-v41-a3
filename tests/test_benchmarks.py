"""Exercise per-engine counters and real SSE clients on a loopback server."""
import asyncio
import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import stream_metrics as sm

try:
    from aiohttp import web
    import bench_2k
    import bench_8k
    import bench_dual
except ImportError:
    web = None


def sample(counts):
    return "\n".join('{}{{engine="{}"}} {}'.format(name, i, count * n)
                     for i, count in enumerate(counts)
                     for name, n in ((sm.ACCEPTED, 3), (sm.DRAFTED, 5), (sm.STEPS, 1), (sm.FINISHED, 1)))


class BenchTests(unittest.TestCase):
    def test_missing_rank_counter_and_reset(self):
        raw = sample([1, 1, 1, 1])
        before = sm.counters(raw)
        partial = sm.counters(raw.replace(sm.STEPS + '{engine="3"}', 'unknown{engine="3"}'))
        with self.assertRaises(ValueError):
            sm.interval(partial, partial)
        with self.assertRaises(ValueError):
            sm.deltas(before, sm.counters(sample([5, 0, 2, 1])))
        with self.assertRaises(ValueError):
            sm.counters(raw + "\n" + raw)
        self.assertEqual(sm.interval(before, sm.counters(sample([5, 1, 2, 1]))), (0.6, 4.0))

    @unittest.skipUnless(web, "aiohttp required")
    def test_delayed_counters_all_benchmarks(self):
        async def go():
            counts = [0] * 4
            seen = []
            pending = []
            async def metrics(req):
                return web.Response(text=sample(pending.pop(0) if pending else counts))

            async def complete(req):
                self.assertEqual(req.headers["Authorization"], "Bearer fixture")
                seen.append((await req.json())["prompt"])
                counts[(len(seen) - 1) % 4] += 1
                pending.append(counts.copy())
                return web.Response(text='data: {"choices":[{"text":"OK"}]}\n\n'
                                    'data: {"usage":{"completion_tokens":2}}\n\ndata: [DONE]\n\n',
                                    content_type="text/event-stream")

            app = web.Application()
            app.router.add_get("/metrics", metrics)
            app.router.add_post("/v1/completions", complete)
            runner = web.AppRunner(app)
            await runner.setup()
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            base = "http://127.0.0.1:{}".format(runner.addresses[0][1])
            headers = {"Authorization": "Bearer fixture"}
            try:
                await bench_dual.run_level(base, "m", list("ABCD"), 10, 4, headers, 1, 4)
                self.assertCountEqual(seen, list("ABCD"))
                await bench_2k.run_level(base, "m", "single", 10, 4, headers, 1, 4)
                await bench_8k.run_level(base, "m", "single", 10, 4, headers, 4)
                self.assertFalse(pending)
            finally:
                await runner.cleanup()

        captured = io.StringIO()
        real_sleep = asyncio.sleep
        async def quick(*args):
            await real_sleep(0)
        with contextlib.redirect_stdout(captured), patch.object(sm.asyncio, "sleep", quick):
            asyncio.run(go())
        for i in range(4):
            self.assertEqual(captured.getvalue().count("rank {} requests=1 acceptance=60.0%".format(i)), 3)

    @unittest.skipUnless(web, "aiohttp required")
    def test_mixed_cold_prompt_follows_all_first_tokens(self):
        async def go():
            gate = asyncio.Event()
            warm = []
            async def fake(session, url, payload, on_first=None):
                if on_first:
                    warm.append(payload["prompt"])
                    on_first()
                    await gate.wait()
                    return "warm"
                self.assertEqual(warm, list("ABCD"))
                self.assertGreater(len(payload["prompt"]), 50000)
                gate.set()
                return "cold"
            with patch.object(bench_dual, "one_request", fake):
                result = await bench_dual.mixed(None, "url", "model", list("ABCD"), 4)
            self.assertEqual(result, ["warm"] * 4 + ["cold"])
        asyncio.run(go())
