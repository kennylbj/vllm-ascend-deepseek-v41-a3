"""CPU-only CLI and patch checks. No device discovery or hardware execution."""
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

# Do this only in a fresh test interpreter. transformers probes torch_npu
# even with device backend autoload off, which requires host libascend_hal.
os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD="0", VLLM_PLUGINS="", OMP_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1")
find_spec = importlib.util.find_spec
importlib.util.find_spec = lambda name, *a, **kw: (
    None if name == "torch_npu" else find_spec(name, *a, **kw))

from vllm.entrypoints.common.cli_args import FlexibleArgumentParser, make_arg_parser
from vllm.platforms import current_platform
from tests.ut import test_dsv41_patches


class ImageTest(unittest.TestCase):
    def test_cli(self):
        # Supply only the CPU device default and Ascend plugin choice. Do not
        # attempt to instantiate the NPU executor or infer a hardware profile.
        from unittest.mock import patch
        with patch.object(current_platform, "device_type", "cpu"):
            parser = make_arg_parser(FlexibleArgumentParser())
        quant = parser._option_string_actions["--quantization"]
        if quant.choices is not None and "ascend" not in quant.choices:
            quant.choices = [*quant.choices, "ascend"]
        # Use an isolated copy so we can exercise the shipped file without
        # inheriting an operator's environment or changing the checkout.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        shutil.copytree("scripts", root / "scripts")
        (root / "config").mkdir()
        config = root / "config/dsv41.local.env"
        config.write_text(Path("config/dsv41.docker.env.example").read_text()
                          .replace("change-me-to-a-long-random-string", "redact-check"))
        config.chmod(0o600)
        clean = {k: v for k, v in os.environ.items() if not k.startswith("DSV41_")}
        effective = subprocess.check_output(["bash", "scripts/serve.sh", "print-args"],
                                            cwd=root, env=clean, text=True).splitlines()
        self.assertNotIn("redact-check", effective)
        production = parser.parse_args(effective[1:])
        self.assertEqual(production.additional_config["enable_fused_mc2"], 1)
        self.assertFalse(production.additional_config["multistream_overlap_shared_expert"])
        self.assertAlmostEqual(production.gpu_memory_utilization, 0.88)
        self.assertEqual(production.max_model_len, 425984)
        self.assertIsNotNone(production.kv_transfer_config)
        for state, replay, bounded in (("0", "0", "0"), ("0", "1", "0"), ("1", "0", "0"),
                                       ("1", "1", "0"), ("1", "0", "1")):
            env = dict(os.environ, DSV41_RUNTIME="docker", DSV41_KV_OFFLOAD=state,
                       DSV41_BOUNDED_MC2=bounded,
                       DSV41_SWA_BOUNDED_REPLAY=replay,
                       DSV41_EXTRA_SERVE_ARGS="--disable-uvicorn-access-log --enable-request-id-headers",
                       DSV41_MODEL="/metadata", DSV41_LB_MODE="external", DSV41_API_KEY="redact-check")
            argv = subprocess.check_output(["bash", "scripts/serve.sh", "print-args"],
                                           env=env, text=True).splitlines()
            self.assertNotIn("redact-check", argv)
            self.assertNotIn("--api-key", argv)
            try:
                args = parser.parse_args(argv[1:])
            except SystemExit as exc:
                self.fail(str(exc))
            self.assertEqual(args.max_model_len, 425984)
            self.assertEqual(args.additional_config["enable_fused_mc2"], int(bounded))
            self.assertIs(args.additional_config["multistream_overlap_shared_expert"], bounded == "0")
            self.assertEqual((args.data_parallel_size, args.tensor_parallel_size), (4, 4))
            self.assertEqual(args.max_num_batched_tokens, 4096)
            self.assertEqual(args.prefix_cache_retention_interval, 4096)
            self.assertEqual(args.swa_bounded_replay, replay == "1")
            self.assertEqual(args.kv_transfer_config is not None, state == "1")
            self.assertFalse(args.additional_config["multistream_engram_overlap"])
            self.assertEqual(args.speculative_config["method"], "dspark")

    def test_env_auth(self):
        from unittest.mock import patch
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from vllm.entrypoints.serve.middleware.register import init_entrypoints_middleware

        app = FastAPI()
        app.get("/v1/models")(lambda: {"data": []})
        args = SimpleNamespace(api_key=None, allowed_origins=[], allow_credentials=False,
                               allowed_methods=[], allowed_headers=[], enable_request_id_headers=False,
                               middleware=[])
        with patch.dict(os.environ, VLLM_API_KEY="offline-fixture"):
            init_entrypoints_middleware(args, app, ())
        with TestClient(app) as client:
            self.assertEqual(client.get("/v1/models").status_code, 401)
            for key, status in (("stale", 401), ("offline-fixture", 200)):
                headers = {"Authorization": "Bearer " + key}
                self.assertEqual(client.get("/v1/models", headers=headers).status_code, status)

    def test_event_wire(self):
        import msgspec
        from vllm.distributed.kv_events import BlockStored
        from scripts.lib.prefix_router import Router, Rank, prefix_digests
        event = BlockStored(block_hashes=[b"1"], parent_block_hash=None,
                            token_ids=[1] * 128, block_size=128, lora_id=None, medium="GPU",
                            lora_name=None, group_idx=0, locality="LOCAL", extra_keys=[None])
        decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(event))
        rank = Rank(0, "http://localhost")
        Router._handle_event(SimpleNamespace(block_size=128), rank, decoded)
        self.assertEqual(rank.matched_blocks(prefix_digests([1] * 128)), 1)

    def test_expert_map(self):
        import torch
        from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager
        for x, y in [([-1, -1], ""), ([0, 1, 0], "0->0, 1->1, 0->2"), ([-1, 0, -1, 1], "0->1, 1->3")]:
            manager = SimpleNamespace(_expert_map=torch.tensor(x))
            self.assertEqual(ExpertMapManager.get_compressed_map_string(manager), y)


if __name__ == "__main__":
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls) for cls in (
        ImageTest, test_dsv41_patches.LookupRpcTest, test_dsv41_patches.LookupMetricsTest,
        test_dsv41_patches.EncodingTest))
    sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
