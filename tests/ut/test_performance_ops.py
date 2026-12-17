"""Run against patched rc1 sources with image Python. No NPU context required."""
import ast
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

ROOT = Path(os.environ.get("ASCEND_SOURCE", "/vllm-workspace/vllm-ascend/vllm_ascend"))


def functions(path, *names, **bindings):
    # Extract Python functions without registering PrivateUse1 operators or
    # initializing distributed groups. Execute the actual installed source.
    tree = ast.parse((ROOT / path).read_text())
    scope = dict(torch=torch, _perf_logger=Mock(), **bindings)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in names:
            node.decorator_list = []
            exec("from __future__ import annotations\n" + ast.unparse(node), scope)
    return [scope[name] for name in names]


class TestPerformanceOps(TestCase):
    def test_slots(self):
        # Model one Triton tile in CPU tensors. Compare every cell including
        # stale positive tail slots, invalid IDs and incomplete C2 groups.
        slots = torch.tensor([-1, 0, 1, 3, 127, 128, 129, 257, 511, 1023])
        pos = torch.tensor([1, 0, 1, 2, 3, 4, 5, 7, 9, 11])
        n = len(slots)
        memory = torch.cat([slots, pos, torch.tensor([0, 9]), torch.full((3*n,), 99)])
        tl = SimpleNamespace(
            arange=torch.arange, program_id=lambda _: 0, int32=torch.int32, int64=torch.int64,
            minimum=lambda x, y: x.clamp_max(y), maximum=lambda x, y: x.clamp_min(y),
            where=torch.where, load=lambda idx, **kw: memory[idx],
            store=lambda idx, x, **kw: memory.index_copy_(0, idx, x.long()),
        )
        kernel, = functions("ops/triton/packed_cache_slot_mapping.py",
                            "_build_packed_cache_slot_mapping_kernel", tl=tl)
        for ratio in (1, 2):
            for skip in (0, 1):
                for page in (64, 96, 128):
                    for fast, narrow in ((False, False), (True, True), (True, False)):
                        shift = page.bit_length() - 1 if fast and page != 96 else -1
                        kernel(0, n, 2*n, 2*n+2, 4*n+2, n, 1, 8, skip, 1, 1, 1,
                               page, ratio, n, fast, narrow, shift)
                        for i, s in enumerate(slots.tolist()):
                            valid = i < 8 and s >= 0 and (
                                ratio == 1 or (not skip and s % 2 and pos[i] % 2))
                            flat = s // ratio if valid else -1
                            self.assertEqual(memory[4*n+2+i].item(), flat)
                            coords = divmod(flat, page) if valid else (-1, -1)
                            self.assertEqual(tuple(memory[2*n+2+2*i:2*n+4+2*i].tolist()), coords)

    def test_wkv(self):
        rank = Mock()
        envs = SimpleNamespace(v41_a3_enabled=lambda name: True)
        from tempfile import TemporaryDirectory
        from safetensors import safe_open
        from safetensors.torch import save_file

        group = SimpleNamespace(cpu_group=object())
        size, load = functions(
            "models/deepseek_v41/engram/layer.py", "_wkv_tp_size", "_load_wkv_shard",
            get_tensor_model_parallel_rank=rank, get_tensor_model_parallel_world_size=lambda: 4,
            get_tp_group=lambda: group, default_weight_loader=torch.Tensor.copy_,
            envs=envs, Path=Path, safe_open=safe_open)
        with TemporaryDirectory() as root, patch.object(torch.distributed, "all_reduce") as vote:
            save_file({"layers.1.engram.wkv.weight": torch.zeros((8, 4), dtype=torch.bfloat16),
                       "layers.14.engram.wkv.weight": torch.zeros((8, 4), dtype=torch.int8)},
                      str(Path(root) / "engram_extra.safetensors"))
            self.assertEqual(size(root, 1, torch.bfloat16, True, 8, 4), 4)
            self.assertIs(vote.call_args.kwargs["group"], group.cpu_group)
            self.assertEqual(vote.call_args.kwargs["op"], torch.distributed.ReduceOp.MIN)
            self.assertEqual(size(root, 1, torch.bfloat16, False, 8, 4), 1)
            self.assertEqual(size(root, 1, torch.bfloat16, True, 9, 4), 1)
            self.assertEqual(size(root, 14, torch.bfloat16, True, 8, 4), 1)
            self.assertEqual(size(root, 1, torch.bfloat16, True, 8, 3), 1)
            self.assertEqual(size(".", 1, torch.bfloat16, True, 8, 4), 1)
            self.assertEqual(vote.call_count, 6)
            # Another TP rank could not read the file. No rank may use a shard.
            vote.side_effect = lambda local, **kw: local.zero_()
            self.assertEqual(size(root, 1, torch.bfloat16, True, 8, 4), 1)
        w = torch.arange(32, dtype=torch.bfloat16).reshape(8, 4)
        pieces = []
        for i in range(4):
            rank.return_value = i
            part = torch.empty_like(w[:2])
            load(part, w)
            pieces.append(part)
        self.assertTrue(torch.equal(torch.cat(pieces), w))
        with self.assertRaises(ValueError):
            load(part, w.float())

    def test_rope_draft_and_main(self):
        full = torch.arange(32).reshape(8, 1, 1, 4)
        buf = torch.zeros_like(full)
        draft = torch.zeros((2, *full.shape), dtype=full.dtype)
        state = SimpleNamespace(registry_summary={"a": {"default"}}, use_index_select=True, reported_select=False,
                                full_rope_cache={"a": (full, -full)},
                                runtime_buffer={"a": {"default": (buf, buf.clone())}},
                                spec_runtime_buffer={"a": {"default": (draft, draft.clone())}})
        lookup, = functions("ops/rope_dsv4.py", "get_cos_and_sin_dsa", _ROPE_STATE=state,
                            RopeDataProxy=lambda data, is_cos: data["a"]["default"][int(not is_cos)])
        pos = torch.tensor([7, 3, 3, 0])
        for index in (None, 2):
            cos, sin = lookup(pos, use_cache=True, draft_index=index)
            self.assertTrue(torch.equal(cos, full[pos]))
            self.assertTrue(torch.equal(sin, -full[pos]))
        self.assertFalse(draft[0].any())
        self.assertTrue(torch.equal(draft[1, :4], full[pos]))

    def test_missing_positions_and_skip(self):
        build, _ = functions("attention/dsa_v41.py", "_build_cache_slots", "compressed_slot_mapping")
        slots = torch.tensor([0, 1, 2, 3, 5, 7], dtype=torch.int32)
        common = SimpleNamespace(slot_mapping=slots, query_start_loc=torch.tensor([0, 4]))
        builder = SimpleNamespace(common_v41_metadata={}, _packed_slots=Mock(),
                                  _uses_a5_packed_cache=False,
                                  _slot_mapping_2d=torch.empty((6, 2), dtype=torch.int32),
                                  _flat_slot_mapping=torch.empty(6, dtype=torch.int64))
        req = SimpleNamespace(cache_kind="long_kv", is_compressor_state=False, positions=None,
                              num_actual_tokens=4, num_actual_reqs=1, num_input_tokens=6,
                              compress_ratio=2, storage_block_size=64)
        build(builder, common, req)
        self.assertEqual(req.flat_slot_mapping.tolist(), [-1, 0, -1, 1, -1, -1])
        build(builder, common, req, skip_ring_state_update=True)
        self.assertEqual(req.flat_slot_mapping.tolist(), [-1] * 6)
        builder._packed_slots.assert_not_called()

    def test_qnorm_guard(self):
        from contextlib import nullcontext
        forward, = functions("attention/dsa_v41.py", "_multistream_qkv",
                             dsv4_dsa_overlap_stream=Mock(), npu_stream_switch=lambda _: nullcontext())
        x = torch.ones((2, 4), dtype=torch.bfloat16)
        w = Mock(_has_communication=False, _is_w8a8_dynamic=True)
        w._quant_method = SimpleNamespace(act_quant_type=torch.int8)
        w.quantize.return_value = (x, None)
        w.matmul.return_value = x
        impl = SimpleNamespace(cv_wq_a=w, cv_wkv=w, cv_wq_b=w, eps=1e-6)
        attn = Mock(head_dim=4)
        attn.dsa_attn.dsa_attn.impl = impl
        attn.indexer.fused_prologue_qw = None
        attn.kv_norm.return_value = x
        attn.q_norm.return_value = x
        attn.q_norm.weight = x[0]
        attn.q_norm.bias = None
        attn.q_norm.variance_epsilon = 1e-20
        builder = Mock(_qnorm_fuse=True, _qnorm_reported=False)
        fused = Mock(return_value=(x, None))
        with patch.object(torch, "npu", Mock(), create=True), patch.object(
            torch.ops._C_ascend, "npu_rms_norm_dynamic_quant", fused, create=True
        ):
            builder.role.is_index_source = True
            _, qr = forward(builder, attn, x, None, None, None)
            self.assertIs(qr, x)
            builder.role.is_index_source = False
            w._has_communication = True
            forward(builder, attn, x, None, None, None)
            fused.assert_not_called()
            w._has_communication = False
            w._quant_method.act_quant_type = torch.float16
            forward(builder, attn, x, None, None, None)
            w._quant_method.act_quant_type = torch.int8
            attn.q_norm.bias = x[0]
            attn.q_norm.bias_loaded = True
            forward(builder, attn, x, None, None, None)
            fused.assert_not_called()
            attn.q_norm.bias_loaded = False
            forward(builder, attn, x, None, None, None)
            fused.assert_called_once_with(x, attn.q_norm.weight, epsilon=1e-20)
            builder.role.is_index_source = True
            attn.indexer.fused_prologue_qw = object()
            _, qr = forward(builder, attn, x, None, None, None)
            self.assertIs(qr[0], x)
            self.assertEqual(fused.call_count, 2)
