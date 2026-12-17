"""Run the shipped patch functions without a driver or an installed vLLM."""

from __future__ import annotations

import hashlib
import logging
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import deploy_startup as deploy
from analyze_serve_log import startup_report
from check_inference import Inference


def additions(name):
    text = next((ROOT / "scripts/patches").glob("*/" + name + "-*.patch")).read_text()
    if name == "0108":
        text = text.split("new file mode 100644")[1].split("diff --git")[0]
    else:
        text = text.split("@@ -1562")[1].split("@@ -1686")[0]
    return "\n".join(s[1:] for s in text.splitlines() if s.startswith("+") and not s.startswith("+++"))


def config():
    return NS(model_config=NS(model="fixture", dtype="bf16", quantization="ascend",
                              hf_config=NS(architectures=["DeepseekV41ForCausalLM"]),
                              max_model_len=360448, original_max_model_len=360448),
              cache_config=NS(num_gpu_blocks_override=None, kv_cache_memory_bytes=None,
                              enable_extensible_kv_cache=False, block_size=128, cache_dtype="auto"),
              compilation_config=NS(cudagraph_mode=NS(name="FULL_DECODE_ONLY"),
                                    decode_cudagraph_capture_request_sizes=[1, 2],
                                    cudagraph_num_of_warmups=1, cudagraph_capture_sizes=[6, 12],
                                    prefill_cudagraph_capture_token_sizes=[]),
              parallel_config=NS(data_parallel_size=4, tensor_parallel_size=4,
                                 pipeline_parallel_size=1, enable_expert_parallel=True),
              speculative_config=NS(method="dspark", num_speculative_tokens=5, enforce_eager=False),
              scheduler_config=NS(max_num_seqs=32, max_num_batched_tokens=4096))


DEVICE = {"vllm_ascend.device.device_config": NS(get_ascend_device_type=lambda: "A3"),
          "vllm_ascend.device.hardware": NS(AscendDeviceType=NS(A3="A3"))}


class AlignmentTest(unittest.TestCase):
    def test_budget_and_null_block(self):
        ns = dict(os=os, logger=logging, _pool_bytes_per_block_from_builder=lambda *a: 10,
                  _max_memory_usage_bytes_from_groups=lambda builder, conf, group: group[0])
        exec(additions("0003"), ns)
        align = ns["_v41_aligned_blocks"]
        c = config()
        with patch.dict(sys.modules, DEVICE), patch.dict(os.environ, DSV41_KV_BLOCK_ALIGNMENT="64",
                                                       VLLM_ENABLE_STARTUP_PLAN="0"):
            for n in [57900, 57901, 57902]:
                self.assertEqual(align(None, c, [[1], [578550]], n), 57856)
                self.assertEqual(align(None, c, [[1], [578551]], n), n)
            self.assertEqual(align(None, c, [[1]], 63), 63)
            for key, value in (("kv_cache_memory_bytes", 123), ("num_gpu_blocks_override", 999),
                               ("enable_extensible_kv_cache", True)):
                c = config()
                setattr(c.cache_config, key, value)
                self.assertEqual(align(None, c, [[1]], 129), 129)
            os.environ["DSV41_KV_BLOCK_ALIGNMENT"] = "0"
            self.assertEqual(align(None, config(), [[1]], 129), 129)


def worker(rank, root, pipe):
    os.chdir(root)
    logging.disable(logging.CRITICAL)
    root = Path.cwd()
    os.environ.update(LOCAL_WORLD_SIZE="16", VLLM_ASCEND_STATIC_KERNEL_FAST_RELOAD="1",
                      VLLM_ASCEND_STATIC_KERNEL_INSTALL_CACHE_DIR=str(root / "static_kernel_install_cache"))
    source = root / "install"

    def gather(values, value, group):
        pipe.send(("vote", value))
        values[:] = pipe.recv()

    def barrier(**kwargs):
        if mode == "timeout":
            raise RuntimeError("simulated barrier timeout")

    def select(path):
        if mode == "load-error" and rank == 3:
            raise RuntimeError("simulated native failure")

    def install(path):
        if mode != "missing-package":
            sk._installed_run_pkgs.add("installed")

    sk = NS(__file__=__file__, _current_install_path=source, _use_process_isolation=True,
            _owns_install_path=os.getpid() if rank == 0 else None, _installed_run_pkgs=set(),
            _install_run_packages=install, get_op_hash=lambda p: "installed", _fx_func_run=lambda: None)
    dist = NS(get_world_size=lambda g: 16, all_gather_object=gather, monitored_barrier=barrier)
    npu = NS(_aclnn_reselect_static_kernel_with_path=select, get_device_name=lambda: "A3",
             _get_deterministic_level=lambda: 0, utils=NS(get_cann_version=lambda: "test"))
    modules = dict(DEVICE, torch=NS(__version__="test", distributed=dist,
                                  are_deterministic_algorithms_enabled=lambda: False),
                   torch_npu=NS(npu=npu, __version__="test"), vllm=NS(envs=NS(VLLM_DISABLE_COMPILE_CACHE=False)))
    modules.update({
        "torch.distributed": dist,
        "vllm.distributed.parallel_state": NS(get_world_group=lambda: NS(cpu_group=0, rank=rank)),
        "vllm.logger": NS(init_logger=logging.getLogger),
        "vllm_ascend.ascend_config": NS(get_ascend_config=lambda: NS(
            ascend_compilation_config=NS(enable_npugraph_ex=False, enable_super_kernel=False))),
        "vllm_ascend.compilation.static_kernel": NS(STATIC_KERNEL_BLACKLIST=[]),
        "npugraph_ex._acl_concrete_graph": NS(static_kernel=sk),
    })
    sys.modules.update(modules)
    ns = {"__name__": "test_snapshot"}
    exec(additions("0108"), ns)
    ns["_hash"] = lambda p: "driver" if p.name == "version.info" else hashlib.sha256(p.read_bytes()).hexdigest()
    validate = ns["_validate"]

    def capture():
        for manager in ("ModelAclGraphManager", "DFlashAclGraphManager"):
            for _ in range(2):
                if not ns["loaded"]:
                    ns["compiler_calls"] += 1
                    sk._fx_func_run()
                    if rank == 0:
                        sk._install_run_packages(root)
                    npu._aclnn_reselect_static_kernel_with_path(source)
                ns["warmups"][manager] += 1
        return "hot" if ns["loaded"] else "native"

    while True:
        mode = pipe.recv()
        if mode == "stop":
            break
        ns["loaded"] = False
        ns["_validate"] = (lambda *args: "invalid") if mode == "unreadable" and rank == 5 else validate
        blocks = [57901, 57901, 57900, 57902][rank // 4] + int(mode == "changed" and rank == 8)
        runner = NS(kv_cache_config=NS(num_blocks=blocks), capture_model=capture)
        try:
            result = ns["capture_with_snapshot"](config(), runner, blocks)
        except RuntimeError as error:
            if "reload-failed" not in str(error) and "simulated barrier timeout" not in str(error):
                raise
            result = "abort"
        assert sk._install_run_packages is install and npu._aclnn_reselect_static_kernel_with_path is select
        pipe.send(("result", result))


class SnapshotTest(unittest.TestCase):
    def test_world(self):
        ctx = multiprocessing.get_context("spawn")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "install/static_kernel/ai_core"
            src.mkdir(parents=True)
            (src / "config.ini").write_text("ok")
            (src / "kernel.o").write_bytes(b"binary")
            (root / "fixture.run").touch()
            cache = root / "static_kernel_install_cache"
            pipes = []
            processes = []
            try:
                for rank in range(16):
                    parent, child = ctx.Pipe()
                    p = ctx.Process(target=worker, args=(rank, tmp, child))
                    p.start()
                    child.close()
                    pipes.append(parent)
                    processes.append(p)

                def launch(mode, expected):
                    for pipe in pipes:
                        pipe.send(mode)
                    while True:
                        responses = []
                        for pipe in pipes:
                            self.assertTrue(pipe.poll(20), "collective stalled in " + mode)
                            responses.append(pipe.recv())
                        if responses[0][0] == "result":
                            self.assertEqual(responses, [("result", expected)] * 16)
                            break
                        self.assertEqual({item[0] for item in responses}, {"vote"})
                        for pipe in pipes:
                            pipe.send([item[1] for item in responses])

                launch("missing-package", "native")
                self.assertFalse(cache.exists())
                launch("cold", "native")
                self.assertEqual(len(list(cache.glob("sk_*/.complete"))), 1)
                launch("hot", "hot")
                launch("timeout", "abort")
                next(cache.glob("sk_*/.complete")).unlink()
                launch("partial", "native")
                launch("hot", "hot")
                launch("unreadable", "native")
                launch("changed", "native")
                self.assertEqual(len([p for p in cache.glob("sk_*/.complete") if ".bad-" not in p.parent.name]), 2)
                for file in cache.rglob("kernel.o"):
                    file.write_bytes(b"corrupt")
                launch("corrupt", "native")
                launch("hot", "hot")
                launch("load-error", "abort")
                launch("quarantined", "native")
            finally:
                for pipe in pipes:
                    try:
                        pipe.send("stop")
                    except OSError:
                        pass
                    pipe.close()
                for p in processes:
                    p.join(2)
                    if p.is_alive():
                        p.terminate()
                        p.join()


class DeploymentTest(unittest.TestCase):
    @patch("deploy_startup.preflight")
    def test_cold_failure_restores_without_retry(self, preflight):
        old, new = Mock(), Mock()
        old.probe.healthy.return_value = False
        new.start.side_effect = ValueError("invalid response")
        with self.assertRaises(ValueError):
            deploy.upgrade(old, new)
        new.start.assert_called_once_with("cold")
        old.start.assert_called_once_with("restore")

    @patch("deploy_startup.preflight")
    def test_preflight_failure_leaves_old_running(self, preflight):
        old, new = Mock(), Mock()
        preflight.side_effect = RuntimeError("unsupported hardware")
        with self.assertRaises(RuntimeError):
            deploy.upgrade(old, new)
        old.stop.assert_not_called()
        new.start.assert_not_called()

    def test_report_requires_real_replay(self):
        lines = ["[v41-sk] hit rank=%d key=sk_abc" % i for i in range(16)]
        lines += ["[v41-sk] captured rank=%d model=32 draft=32 compiler_calls=0" % i for i in range(16)]
        self.assertFalse(startup_report(lines)["snapshot_verified"])
        lines.append("ACL graph replay is active")
        self.assertTrue(startup_report(lines)["snapshot_verified"])
        self.assertFalse(startup_report(lines + [lines[16][:-1] + "1"])["snapshot_verified"])
        self.assertFalse(startup_report(lines[1:])["snapshot_verified"])
        lines += ["[op_compiler] static kernel compile start", "Capturing dspark CUDA graphs",
                  "[op_compiler] static kernel compile start"]
        report = startup_report(lines)
        self.assertFalse(report["snapshot_verified"])
        self.assertEqual((report["model_compiles"], report["draft_compiles"]), (1, 1))

    @patch("deploy_startup.preflight")
    def test_miss_keeps_new_service(self, preflight):
        old, new = Mock(), Mock()
        new.start.return_value = {"snapshot_verified": False}
        deploy.upgrade(old, new)
        self.assertEqual(new.start.call_count, 2)
        old.start.assert_not_called()

    @patch("deploy_startup.preflight")
    def test_bounded_recovery_then_rollback(self, preflight):
        old, new = Mock(), Mock()
        old.probe.healthy.return_value = False
        new.start.side_effect = [{}, RuntimeError(), RuntimeError()]
        new.reload_failed.return_value = True
        with self.assertRaises(RuntimeError):
            deploy.upgrade(old, new)
        self.assertEqual(new.start.call_count, 3)
        old.start.assert_called_once_with("restore")

    def test_reasoning_only_is_not_healthy(self):
        with self.assertRaises(ValueError):
            Inference.answer({"choices": [{"message": {"reasoning": "partial"}, "finish_reason": "stop"}]})
