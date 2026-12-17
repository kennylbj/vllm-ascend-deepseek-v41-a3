"""Exercise the launcher and streaming metrics on a host with no NPU."""
import asyncio
import json
from pathlib import Path
import shlex
import sys
import tempfile
from types import SimpleNamespace
import unittest

from test_container import ROOT, clean_env, run

sys.path.insert(0, str(ROOT / "scripts"))
import bench_performance as bench


class LaunchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = home = Path(tmp.name).resolve()
        (home / "bin").mkdir()
        (home / "config.json").write_text("{}")
        for name in ("vllm", "vllm-ascend"):
            marker = home / "vllm-workspace" / name / ".patches-applied.d"
            marker.mkdir(parents=True)
            (marker / "manifest.json").write_text("{}")
        for name in ("python3.12", "python3"):
            stub = home / "bin" / name
            stub.write_text("""#!/bin/bash
unset PYTHONHOME
if [[ "$1" == */patch_install.py ]]; then
  [[ "${!#}" == verify && "$DSV41_TEST_PATCHED" == 1 ]]
  exit $?
fi
if [ "$1" = -m ]; then
  printf '%s\\n' "$PWD" "$@" > "$DSV41_RESULTS/args"
  printf '%s\\n' "$VLLM_ASCEND_STATIC_KERNEL_FAST_RELOAD" "$DSV41_KV_BLOCK_ALIGNMENT" \\
    "$VLLM_ASCEND_STATIC_KERNEL_INSTALL_CACHE_DIR" "$TRITON_CACHE_DIR" "$NUMBA_CACHE_DIR" > "$DSV41_RESULTS/cache-env"
  env | grep '^VLLM_ASCEND_V41_' > "$DSV41_RESULTS/gates"
  exit 0
fi
exec """ + shlex.quote(sys.executable) + ' "$@"\n')
            stub.chmod(0o755)
        self.env = clean_env(
            DSV41_ROOTFS=str(home), DSV41_MODEL=str(home), DSV41_RESULTS=str(home), DSV41_PID_DIR=str(home),
            DSV41_STATE_DIR=str(home), DSV41_CANN_HOME=str(home), DSV41_API_KEY="secret",
            DSV41_ALLOW_MULTI="1", DSV41_RUNTIME="native", DSV41_PYTHONHOME=str(home),
            DSV41_KV_OFFLOAD="0", DSV41_TEST_PATCHED="1", DSV41_LB_MODE="internal")

    def launch(self, success=True, **options):
        result = run(["bash", str(ROOT / "scripts/serve.sh"), "run"], dict(self.env, **options))
        self.assertEqual(result.returncode == 0, success, result.stderr)
        if not success:
            return result.stderr
        args = (self.home / "args").read_text().splitlines()
        self.assertEqual(args[args.index("serve") + 1], str(self.home))
        self.assertIn("--no-swa-bounded-replay", args)
        self.assertNotIn("secret", result.stdout)
        config = json.loads(args[args.index("--additional-config")+1])["ascend_compilation_config"]
        self.assertFalse(config["enable_super_kernel"] or config["enable_npugraph_ex"])
        gates = dict(line.split("=") for line in (self.home / "gates").read_text().splitlines())
        self.assertEqual(len(gates), 6)
        return args[0], args[args.index("--renderer-num-workers")+1], config["enable_static_kernel"], gates

    def test_defaults_cache_isolation_and_baseline(self):
        cwd, workers, static, gates = self.launch()
        self.assertEqual(Path(cwd).parent, self.home / "static-kernel")
        self.assertEqual((workers, static, set(gates.values())), ("4", True, {"1"}))
        self.assertEqual(self.launch(DSV41_PERF_PROFILE="optimized")[0], cwd)
        self.assertNotEqual(self.launch(DSV41_TP="2")[0], cwd)
        manifest = self.home / "vllm-workspace/vllm-ascend/.patches-applied.d/manifest.json"
        manifest.write_text('{"series":["changed"]}')
        self.assertNotEqual(self.launch()[0], cwd)
        _, workers, static, gates = self.launch(DSV41_PERF_PROFILE="baseline",
                                              DSV41_STATIC_KERNEL="1", DSV41_RENDERER_NUM_WORKERS="8")
        self.assertEqual((workers, static, set(gates.values())), ("1", False, {"0"}))

    def test_individual_switches_and_validation(self):
        _, workers, static, gates = self.launch(DSV41_TRITON_SLOT_MAPPING="0", DSV41_RENDERER_NUM_WORKERS="2")
        self.assertEqual((workers, static), ("2", True))
        self.assertEqual(gates["VLLM_ASCEND_V41_SLOT_MAPPING_SCALAR"], "0")
        self.assertEqual(gates["VLLM_ASCEND_V41_DSA_METADATA_OPT"], "1")
        self.assertIn("补丁校验失败", self.launch(False, DSV41_TEST_PATCHED="0"))
        self.launch(False, DSV41_ROPE_INDEX_SELECT="maybe")
        self.launch(False, DSV41_ORIGINAL_PATCHES="1")
        self.launch(DSV41_PERF_PROFILE="baseline", DSV41_ORIGINAL_PATCHES="1")

    def test_snapshot_flags_and_buckets(self):
        def settings():
            return (self.home / "cache-env").read_text().splitlines()

        def graph():
            args = (self.home / "args").read_text().splitlines()
            return json.loads(args[args.index("--compilation-config") + 1])

        cwd = self.launch()[0]
        self.assertEqual(settings(), ["1", "64", cwd + "/static_kernel_install_cache",
                                      cwd + "/triton", cwd + "/numba"])
        self.assertEqual({(n + 5) // 6 for n in graph()["cudagraph_capture_sizes"]}, set(range(1, 33)))
        self.assertEqual(self.launch(DSV41_STATIC_KERNEL_FAST_RELOAD="0")[0], cwd)
        self.assertEqual(settings()[0], "0")
        marker = self.home / "static-kernel/disable-fast-reload"
        marker.touch()
        self.assertEqual(self.launch()[0], cwd)
        self.assertEqual(settings()[0], "0")
        marker.unlink()
        self.assertNotEqual(self.launch(DSV41_KV_BLOCK_ALIGNMENT="0")[0], cwd)
        self.assertNotEqual(self.launch(DSV41_DECODE_BUCKETS="15")[0], cwd)
        self.assertNotIn("cudagraph_capture_sizes", graph())
        self.assertEqual(graph()["decode_cudagraph_capture_request_sizes"],
                         [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32])
        self.launch(DSV41_PERF_PROFILE="baseline")
        self.assertEqual(settings()[:2], ["0", "0"])
        self.launch(VLLM_DISABLE_COMPILE_CACHE="1")
        self.assertEqual(settings()[:2], ["0", "0"])
        self.launch(False, DSV41_DECODE_BUCKETS="15", DSV41_CUDAGRAPH_SIZES="2,4")
        self.launch(False, DSV41_DECODE_BUCKETS="16")
        self.launch(False, DSV41_KV_BLOCK_ALIGNMENT="-64")
        self.launch(False, DSV41_STATIC_KERNEL_FAST_RELOAD="2")

    def test_templates(self):
        for file in (ROOT / "config").glob("*.env.example"):
            result = run(["bash", "-c", '. "$1"; echo "$DSV41_PERF_PROFILE $DSV41_MODEL"', "bash", str(file)], clean_env())
            self.assertEqual(result.returncode, 0)
            self.assertTrue(result.stdout.startswith("optimized "))
            self.assertIn("1214-w4a8-Ascend", result.stdout)


class BenchmarkTest(unittest.TestCase):
    def test_metrics_missing_and_reset(self):
        text = "\n".join('vllm:{}{{{}="{}"}} 10'.format(key, label, i)
                         for key in list(bench.COUNTERS) + [bench.GAUGE]
                         for i, label in enumerate(["engine", "dsv41_rank"]))
        before = bench.metrics(text)
        after = bench.metrics(text.replace(" 10", " 12"))
        sample = dict(ttft_ms=100, tpot_ms=10, cached=8)
        for dp, a, b, valid in ((2, before, after, True), (4, before, after, False),
                                (2, after, before, False)):
            rows = bench.differences(a, b, dp)
            case = bench.summarize([sample], 2, rows, 4)
            self.assertEqual(case["metrics_complete"], valid)
            self.assertEqual(case["acceptance"], 1 if valid else None)
        self.assertEqual(bench.targets([2048, 131072], 131072, 256, 512), [2048, 130304])
        a = bench.prompt("one", "x", (64, 2))
        self.assertTrue(a[:128] == bench.prompt("one", "y", (64, 2))[:128])
        self.assertTrue(a[:128] != bench.prompt("two", "x", (64, 2))[:128])

    def test_sse_length_and_completion(self):
        class Response:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            def raise_for_status(self):
                pass

            @property
            async def content(self):
                yield b'data: {"choices":[{"text":"a"}]}'
                yield b'data: {"choices":[{"text":"b","finish_reason":"length"}]}'
                yield b'data: {"usage":{"prompt_tokens":128,"completion_tokens":2}}'
                if self.done:
                    yield b'data: [DONE]'

        response = Response()
        client = SimpleNamespace(post=lambda *a, **kw: response)
        args = SimpleNamespace(url="", model="test")
        for done, size, expected in [(True, 128, None), (False, 128, "incomplete_stream"),
                                     (True, 130, "length_mismatch")]:
            response.done = done
            sample = asyncio.run(bench.request(client, args, "x", size, 2))
            self.assertEqual(sample.get("error"), expected)

    def test_matrix_with_mock_server(self):
        from aiohttp import web

        async def exercise(path):
            count = 0

            def length(text):
                return 52 + text.count(bench.TEXT) * 24 + text.count(" A")

            async def models(req):
                return web.json_response({"data": [{"id": "test", "max_model_len": 4096}]})

            async def tokenize(req):
                return web.json_response({"count": length((await req.json())["prompt"])})

            async def metrics(req):
                return web.Response(text="\n".join(
                    'vllm:{}{{engine="0"}} {}'.format(key, count) for key in list(bench.COUNTERS) + [bench.GAUGE]))

            async def complete(req):
                nonlocal count
                body = await req.json()
                output = body["max_tokens"]
                count += output
                chunks = [{"choices": [{"text": "x"}]},
                          {"choices": [{"text": "y", "finish_reason": "length"}]},
                          {"usage": {"completion_tokens": output, "prompt_tokens": length(body["prompt"]),
                                     "prompt_tokens_details": {"cached_tokens": 0}}}]
                return web.Response(text="".join("data: " + json.dumps(c) + "\n\n" for c in chunks)
                                    + "data: [DONE]\n\n", content_type="text/event-stream")

            app = web.Application()
            app.add_routes([web.get("/v1/models", models), web.get("/metrics", metrics),
                            web.post("/tokenize", tokenize), web.post("/v1/completions", complete)])
            runner = web.AppRunner(app)
            await runner.setup()
            try:
                await web.TCPSite(runner, "127.0.0.1", 0).start()
                args = SimpleNamespace(url="http://127.0.0.1:{}".format(runner.addresses[0][1]),
                                       timeout=10, model="test", output=4, sizes=[2048, 8192], reserve=512,
                                       modes=["cold", "hot", "four"], concurrency=[4], trials=1,
                                       dp=1, seed="fixed", out=path)
                self.assertEqual(await bench.main(args), 0)
            finally:
                await runner.cleanup()

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bench"
            asyncio.run(exercise(path))
            cases = json.loads(path.with_suffix(".json").read_text())["cases"]
            self.assertEqual(len(cases), 6)
            self.assertTrue(all(c["ok"] == 4 for c in cases))
            self.assertIn("3580/four/4", path.with_suffix(".md").read_text())
