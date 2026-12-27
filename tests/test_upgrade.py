import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import acceptance
import checkpoint
import memcache_service
from stream_metrics import counters, interval


class UpgradeTests(unittest.TestCase):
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
        self.assertEqual(interval(start, end, 5), (0.6, 4.0))
        for invalid in (start, {}, snapshot(0, 5, 1)):
            with self.assertRaises(ValueError):
                interval(start, invalid, 5)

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

    def test_probe_closes_on_error(self):
        store = Mock()
        store.init.return_value = store.put.return_value = 0
        with unittest.mock.patch.object(memcache_service.signal, "signal"):
            with self.assertRaises(RuntimeError):
                memcache_service.run(store, True)
        store.close.assert_called_once()
        store.remove.assert_called_once()
