import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "lib"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "tools"))
import acceptance
import checkpoint
import memcache_service
from stream_metrics import counters, interval


class UpgradeTests(unittest.TestCase):
    def test_bounded_profile_requires_every_worker_and_rank(self):
        normal = ["DSV41_DRAFT_LOAD pid={0}{1} tp={1} params=125\n"
                  "DSV41_DRAFT_FULL dp={0} tp={1} async=True hma=True swa=False k=5".format(i, j)
                  for i in range(4) for j in range(4)]
        markers = ["DSV41_MC2 dp={} tp={} limit=192 fused=24,8 alltoall=24 kv_bytes=42 graph_bytes=7".format(i, j)
                   for i in range(4) for j in range(4)]
        sizes = ["(EngineCore_DP{} pid=2) NPU KV cache size: 425,984 tokens".format(i) for i in range(4)]
        good = markers + sizes
        acceptance.validate_runtime(normal + good, 4, 4, 5, False, True)
        with self.assertRaises(RuntimeError):
            acceptance.validate_runtime(normal + good, 4, 4, 5, False)
        for bad in (good[1:], good[:-1], good + markers[:1], [good[0].replace("192", "193")] + good[1:],
                    [good[0].replace("bytes=7", "bytes=0")] + good[1:],
                    [good[0].replace("24,8", "24")] + good[1:], good[:-1] + [good[-1].replace("984", "983")]):
            with self.assertRaises(RuntimeError):
                acceptance.validate_runtime(normal + bad, 4, 4, 5, False, True)

    def test_expert_layout_rejects_missing_or_incompatible_projections(self):
        cfg = dict(hidden_size=5120, moe_intermediate_size=2304, num_hidden_layers=40, n_routed_experts=384,
                   dspark_n_routed_experts=128, n_shared_experts=1, num_experts_per_tok=6, dspark_num_experts_per_tok=3)
        class Types(dict):
            def get(self, key):
                return "W8A8_DYNAMIC" if ".shared_experts." in key else "W4A8_DYNAMIC"

        class Index:
            missing = None

            def __contains__(self, key):
                return key != self.missing

        index = Index()
        checkpoint.verify_expert_layout(cfg, Types(), index)
        for index.missing in ("mtp.2.ffn.experts.127.w3.scale_bias", "layers.39.ffn.shared_experts.w2.weight_scale",
                              "layers.0.ffn.experts.0.w1.weight"):
            with self.assertRaises(ValueError):
                checkpoint.verify_expert_layout(cfg, Types(), index)

    @staticmethod
    def engram_shard(root, filename, entries):
        # Only the active projections appear in the index for engram_extra.
        data = {"layers.1.engram.q_weight": {"dtype": "I8", "shape": [1], "data_offsets": [0, 1]}}
        end = 1
        for name, shape, dtype in entries:
            size = shape[0] * shape[1] * (4 if dtype == "F32" else 1)
            data[name] = {"dtype": dtype, "shape": shape, "data_offsets": [end, end + size]}
            end += size
        encoded = json.dumps(data).encode()
        path = Path(root) / filename
        path.write_bytes(len(encoded).to_bytes(8, "little") + encoded + bytes(end))
        return path

    def test_engram_extra_accepts_only_the_four_unindexed_placeholders(self):
        keys = {"layers.1.engram.q_weight"}
        entries = [("layers.{}.engram.embed.{}".format(layer, field), [1, 1], dtype)
                   for layer in (1, 14) for field, dtype in (("scale", "F32"), ("weight", "I8"))]
        with tempfile.TemporaryDirectory() as root:
            path = self.engram_shard(root, "engram_extra.safetensors", entries)
            checkpoint.header(path, keys)
            for name, _, _ in entries:
                with self.subTest(indexed=name), self.assertRaisesRegex(ValueError, name):
                    checkpoint.header(path, keys | {name})
            with self.assertRaises(ValueError):
                checkpoint.header(path, None)
            with self.assertRaisesRegex(ValueError, "incomplete shard"):
                checkpoint.header(path, keys | {"layers.14.engram.q_weight"})

    def test_engram_placeholders_reject_drift_and_other_shards(self):
        keys = {"layers.1.engram.q_weight"}
        name = "layers.1.engram.embed.scale"
        with tempfile.TemporaryDirectory() as root:
            for filename, shape, dtype in (
                ("engram_extra.safetensors", [1, 2], "F32"),
                ("engram_extra.safetensors", [1, 1], "I8"),
                ("layers_1_engram_embed.scale.safetensors", [1, 1], "F32"),
            ):
                with self.subTest(file=filename, shape=shape, dtype=dtype):
                    path = self.engram_shard(root, filename, [(name, shape, dtype)])
                    with self.assertRaises(ValueError) as error:
                        checkpoint.header(path, keys)
                    self.assertIn(filename, str(error.exception))
                    self.assertIn(name, str(error.exception))

    def test_header_rejects_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.safetensors"
            entry = json.dumps({"x": {"data_offsets": [0, 2]}}).encode()
            path.write_bytes(len(entry).to_bytes(8, "little") + entry + b"12")
            checkpoint.header(path, {"x"})
            with self.assertRaises(ValueError):
                checkpoint.header(path, {"other"})
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                checkpoint.header(path, {"x"})

    def test_release_manifest(self):
        pins = checkpoint.MANIFEST.read_text().splitlines()
        self.assertEqual(len({line.split()[1] for line in pins}), 90)
        self.assertEqual(sum("mtpq-" in line for line in pins), 4)
        self.assertEqual(sum("engram_int8/" in line for line in pins), 4)

    def test_interval(self):
        def snapshot(a, d, n):
            return counters("\n".join('vllm:spec_decode_num_' + key + '_total{engine="0"} ' + str(value)
                for key, value in (("accepted_tokens", a), ("draft_tokens", d), ("drafts", n))))
        start, end = snapshot(50, 100, 20), snapshot(56, 110, 22)
        self.assertEqual(interval(start, end), (0.6, 4.0))
        for invalid in (start, {}, snapshot(0, 5, 1)):
            with self.assertRaises(ValueError):
                interval(start, invalid)

    def test_stream(self):
        chunks = [b'data: {"choices":[{"delta":{"role":"assistant"}}]}',
                  b'data: {"choices":[{"delta":{"content":"7319"}}]}',
                  b'data: {"usage":{"completion_tokens":2}}', b'data: [DONE]']
        self.assertEqual(acceptance.stream(chunks)[0], "7319")
        for bad in (chunks[:-1], chunks[2:], [b'data: {"error":"backend"}']):
            with self.assertRaises(RuntimeError):
                acceptance.stream(bad)

    def test_remote_hit_requires_backend_read(self):
        names = ("external_prefix_cache_hits", "ascend_store_load_get_keys")
        before = dict.fromkeys(names, 1)
        def snapshot(hit, reads):
            return ("vllm:external_prefix_cache_hits_total{engine=\"1\"} %d\n"
                    "vllm:ascend_store_load_get_keys_total{engine=\"1\"} %d\n" % (hit, reads)).encode()
        with unittest.mock.patch.object(acceptance, "read_url") as read, \
                unittest.mock.patch.object(acceptance.time, "sleep"):
            read.return_value = snapshot(1000, 1)
            with self.assertRaises(RuntimeError):
                acceptance.assert_increase("rank1", {}, before, names)
            read.return_value = snapshot(1000, 2)
            acceptance.assert_increase("rank1", {}, before, names)

    def test_runtime_requires_each_rank_and_real_graph(self):
        lines = ["DSV41_DRAFT_LOAD pid={0}{1} tp={1} params=125\nDSV41_DRAFT_FULL dp={0} tp={1} async=True hma=True swa=False k=5".format(i, j)
                 for i in range(4) for j in range(4)]
        acceptance.validate_runtime(lines, 4, 4, 5, False)
        for bad in ([l.replace("params=125", "params=124") for l in lines], lines[:-1], lines[1:] + [lines[1]], ["capturing graph"],
                    [line.replace("async=True", "async=False") for line in lines],
                    [line.replace("hma=True", "hma=False") for line in lines]):
            with self.assertRaises(RuntimeError):
                acceptance.validate_runtime(bad, 4, 4, 5, False)
        enabled = [line.replace("swa=False", "swa=True") for line in lines]
        with self.assertRaises(RuntimeError):
            acceptance.validate_runtime(enabled, 4, 4, 5, True)
        acceptance.validate_runtime(enabled + ["Ascend MRV2 decoder bounded replay: layers 20-39"],
                                    4, 4, 5, True)

    def test_runtime_check_pins_launch_and_uses_each_rank(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(DSV41_PID_DIR=tmp, DSV41_INSTANCE_ID="fixture", DSV41_RESULTS=tmp,
                       DSV41_SERVED_NAME="alias", DSV41_EXPECTED_CACHE_ID="current",
                       DSV41_DP="4", DSV41_TP="4", DSV41_SWA_BOUNDED_REPLAY="0")
            run = "dsv41rc1-20261227_111111-456"
            pointer = Path(tmp) / "fixture.run"
            log = Path(tmp) / ("serve_" + run + ".log")
            log.write_text("".join(
                "DSV41_DRAFT_LOAD pid={0}{1} tp={1} params=125\nDSV41_DRAFT_FULL dp={0} tp={1} async=True hma=True swa=False k=5\n".format(i, j)
                for i in range(4) for j in range(4)))
            ranks = ["http://rank{}".format(i) for i in range(4)]
            headers = {"Authorization": "Bearer fixture"}
            seen = []

            def probe(url, body, auth):
                self.assertEqual(headers, auth)
                self.assertEqual(body["model"], "alias")
                seen.append(url)
                return io.BytesIO(b'{"choices":[{"message":{"content":"1 2"}}]}')

            with unittest.mock.patch.object(acceptance, "post", probe):
                pointer.write_text(run + " stale")
                with self.assertRaisesRegex(RuntimeError, "settings changed"):
                    acceptance.runtime_check(env, headers, ranks)
                self.assertFalse(seen)
                pointer.write_text(run + " current")
                acceptance.runtime_check(env, headers, ranks)
                self.assertEqual(seen, [r + "/v1/chat/completions" for r in ranks])

    def test_prefix_answers_depend_on_branch(self):
        cases = list(acceptance.retrieval_cases("filler ", 1000))
        self.assertEqual(len(set(answer for _, answer in cases)), 3)
        for text, answer in cases:
            self.assertTrue(all(v in text[:-200] and v not in text[-200:] for v in answer.split()))
        self.assertEqual(cases[0][1].split()[:2], cases[1][1].split()[:2])
        self.assertNotEqual(cases[0][1].split()[1], cases[2][1].split()[1])

    def test_reuse_thresholds_and_edit_boundaries(self):
        for replay in ("0", "1"):
            env = dict(DSV41_SWA_BOUNDED_REPLAY=replay)
            margin = 4096 + 128 + int(replay) * 128
            for label, shared, percent, floor in (
                    ("local", 70000, 90, 63000), ("remote", 70000, 80, 56000),
                    ("tail edit", 63000, 80, 63000 - margin),
                    ("middle edit", 35000, 80, 35000 - margin),
                    ("follow-up", 69900, 90, 62910)):
                acceptance.verify_reuse(label, floor, 70000, shared, percent, env)
                for bad in (None, 0, 128, floor - 1, shared + 1):
                    with self.assertRaises(RuntimeError):
                        acceptance.verify_reuse(label, bad, 70000, shared, percent, env)
        self.assertEqual(acceptance.common_prefix([1, 2, 3], [1, 2, 4]), 2)
        self.assertEqual(acceptance.common_prefix([1, 2], [1, 2, 3]), 2)

    def test_credential_permissions_checked_before_sourcing(self):
        import shutil
        from test_container import ROOT, clean_env, run
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            (root / "config").mkdir()
            script = root / "scripts/common.sh"
            shutil.copyfile(ROOT / "scripts/common.sh", script)
            for name in ("dsv41.env", "dsv41.local.env"):
                path = root / "config" / name
                path.write_text("echo fixture-loaded\n")
                path.chmod(0o644)
                result = run(["bash", str(script)], clean_env())
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("fixture-loaded", result.stdout)
                self.assertIn("0600", result.stderr)
                for mode in (0o600, 0o400):
                    path.chmod(mode)
                    result = run(["bash", str(script)], clean_env())
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("fixture-loaded", result.stdout)
                target = root / "target"
                path.rename(target)
                path.symlink_to(target)
                result = run(["bash", str(script)], clean_env())
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("fixture-loaded", result.stdout)
                path.unlink()
                target.unlink()

    def test_probe_closes_on_error(self):
        store = Mock()
        store.init.return_value = store.put.return_value = 0
        with unittest.mock.patch.object(memcache_service.signal, "signal"):
            with self.assertRaises(RuntimeError):
                memcache_service.run(store, True)
        store.close.assert_called_once()
        store.remove.assert_called_once()
