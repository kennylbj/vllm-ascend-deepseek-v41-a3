"""Run the installed A3 selection and sync logic with simulated groups, no driver."""
from __future__ import annotations

from abc import ABC, abstractmethod
import ast
import bisect
import math
from contextlib import redirect_stdout
from dataclasses import dataclass
from enum import Enum
from io import StringIO
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

root = Path("/vllm-workspace/vllm-ascend/vllm_ascend")
source = root / "ascend_forward_context.py"


def extract(path, *names):
    nodes = []
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            nodes.append(node)
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in names:
            nodes.append(node)
    assert len(nodes) == len(names), names
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), globals())


extract(Path("/vllm-workspace/vllm/vllm/config/compilation.py"), "decode_cudagraph_capture_shapes")
extract(root / "utils.py", "requires_collective_draft_step", "should_skip_allreduce_across_dp_group",
        "can_force_lockstep_draft_without_dp_sync")
QuantType = NS(NONE=0, W4A8=1, W4A8MXFP=2)
MoECommPolicy = NS(ALLGATHER="ag")
logger = NS(debug=lambda *args: None)
with patch.dict(os.environ, DSV41_BOUNDED_MC2="1"):
    extract(source, "MoECommType", "DSV41_BOUNDED_MC2", "_DSV41_LIMIT", "validate_dsv41_mc2",
            "_select_fused_or_capacity_moe_comm_method", "select_moe_comm_method", "select_draft_moe_comm_routes",
            "get_standard_mc2_capacity", "get_mc2_tokens_capacity", "set_mc2_tokens_capacity",
            "_DISPATCH_FFN_COMBINE_TOKENS_PER_RANK_LIMIT", "_MC2_TOKENS_PER_RANK_LIMIT")
assert DSV41_BOUNDED_MC2
_MOE_COMM_SELECTORS = {"A3": _select_fused_or_capacity_moe_comm_method}
_mc2_tokens_capacity = None
ascend = NS(enable_prefill_mc2=False, enable_fused_mc2=1, enable_shared_expert_dp=False,
            multistream_overlap_shared_expert=False, scheduler_config=NS(recompute_scheduler_enable=False),
            ascend_compilation_config=NS(enable_npugraph_ex=False), get_mc2_comm_alg=lambda: "",
            finegrained_tp_config=NS(requires_graph=lambda config: False))
group = NS(world_size=16)
get_ascend_config = lambda: ascend
get_ep_group = lambda: group
get_current_hardware_profile = lambda: NS(moe_comm_policy="A3")
is_mega_moe_supported = lambda: False
use_cann_megamoe = requires_lmhead_dp_sync = lambda config: False
is_moe_model = is_drafter_moe_model = lambda config: True
get_potential_max_tokens = lambda: 192
CUDAGraphMode = NS(FULL_DECODE_ONLY=NS(separate_routine=lambda: True))
cg = NS(cudagraph_capture_sizes=[192], max_cudagraph_capture_size=192, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        decode_cudagraph_capture_request_sizes=list(range(1, 33)), max_decode_cudagraph_capture_tokens=None,
        max_prefill_cudagraph_capture_tokens=192)
parallel = NS(tensor_parallel_size=4, data_parallel_size=4, enable_expert_parallel=True,
              prefill_context_parallel_size=1, enable_eplb=False)
spec = NS(method="dspark", num_speculative_tokens=5, uses_dynamic_speculative_decoding=lambda: False,
          draft_model_config=NS(draft_moe_quant_types={"mtp." + str(i): 1 for i in range(3)}))
cfg = NS(compilation_config=cg, scheduler_config=NS(max_num_batched_tokens=4096, max_num_seqs=32),
         get_decode_cudagraph_query_lens=lambda q: {q: 32}, parallel_config=parallel, lora_config=None,
         speculative_config=spec, kv_transfer_config=NS(is_kv_consumer=True),
         model_config=NS(max_model_len=425984, hf_config=NS(model_type="deepseek_v41")))
device = NS(AscendDeviceType=NS(A3="a3"), get_ascend_device_type=lambda: "a3")
with patch.dict(sys.modules, {
    "vllm.config.compilation": NS(decode_cudagraph_capture_shapes=decode_cudagraph_capture_shapes),
    "vllm_ascend.device.device_config": device,
    "vllm_ascend.ascend_forward_context": sys.modules[__name__],
    "vllm_ascend.utils": sys.modules[__name__],
    "vllm_ascend.ops.fused_moe.moe_comm_method": NS(MoECommType=MoECommType),
}):
    set_mc2_tokens_capacity(cfg, 32, 6)
    assert get_mc2_tokens_capacity() == 192
    validate_dsv41_mc2(cfg, 192)
    for obj, key, value in (
        (parallel, "enable_expert_parallel", False), (group, "world_size", 8),
        (device, "get_ascend_device_type", lambda: "a2"), (cfg, "lora_config", object()),
        (parallel, "tensor_parallel_size", 8), (spec, "num_speculative_tokens", 3),
        (ascend, "enable_fused_mc2", 0), (ascend, "enable_fused_mc2", 2), (ascend, "enable_fused_mc2", 3),
        (ascend.ascend_compilation_config, "enable_npugraph_ex", True), (ascend, "enable_prefill_mc2", True),
        (ascend, "enable_shared_expert_dp", True), (ascend, "multistream_overlap_shared_expert", True),
        (ascend.scheduler_config, "recompute_scheduler_enable", True),
        (cfg.model_config.hf_config, "model_type", "other"),
        (sys.modules["vllm_ascend.utils"], "should_skip_allreduce_across_dp_group", lambda *a, **kw: True),
    ):
        with patch.object(obj, key, value):
            try:
                validate_dsv41_mc2(cfg, 192)
            except RuntimeError:
                continue
            raise AssertionError(key)

for n in range(1, 4097):
    for counts in ((n, n, n, n), (0, 1, n, 0), (n, min(n, 192), min(n, 193), 1)):
        high = max(counts)
        expected = MoECommType.FUSED_MC2 if high <= 192 else MoECommType.ALLTOALL
        assert select_moe_comm_method(high, cfg) == expected
        assert select_draft_moe_comm_routes(high, cfg) == (expected, {})
assert select_moe_comm_method(0, cfg) == MoECommType.ALLTOALL
# KVConnector._start_load_kv can construct a metadata-only forward context.
assert select_moe_comm_method(None, cfg) == MoECommType.ALLTOALL
assert select_draft_moe_comm_routes(None, cfg) == (MoECommType.ALLTOALL, {})
with patch.object(sys.modules[__name__], "_mc2_tokens_capacity", None):
    assert select_moe_comm_method(1, cfg) == MoECommType.ALLTOALL
DSV41_BOUNDED_MC2 = False
assert select_moe_comm_method(4096, cfg) == MoECommType.FUSED_MC2
ascend.enable_fused_mc2 = 0
assert select_moe_comm_method(192, cfg) == MoECommType.MC2
assert select_moe_comm_method(193, cfg) == MoECommType.ALLTOALL
print("Installed TP4/EP16 target, draft, capacity and DP synchronization guards passed")


# Invoke both installed dispatch bodies with fake kernels and tagged tensors.
# A detached tensor must still address the original NZ storage.
def method(path, cls, name):
    tree = ast.parse((root / path).read_text())
    owner, = (c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == cls)
    func, = (f for f in owner.body if isinstance(f, ast.FunctionDef) and f.name == name)
    func.decorator_list = []
    local = {}
    exec(compile(ast.Module(body=[func], type_ignores=[]), path, "exec"), globals(), local)
    return local[name]


class TokenDispatcherWithMC2(NS):
    ep_world_size = 16
    moe_all_to_all_group_name = "ep"


class Tensor:
    dtype = "bf16"

    def detach(self):
        return self


DSV41_BOUNDED_MC2 = True
ascend.enable_fused_mc2 = 1
platform_hook = method("platform.py", "NPUPlatform", "set_additional_forward_context")
_is_decode_only_node = lambda config: False
get_mrv2_draft_routing_config = lambda: draft
get_mc2_mask = lambda: None
get_mrv2_in_profile_run = lambda: False
with patch.dict(sys.modules, {
    "vllm.config": NS(CUDAGraphMode=NS(NONE=0)),
    "vllm.distributed": NS(get_dp_group=lambda: NS(world_size=4), get_tensor_model_parallel_world_size=lambda: 4),
    "vllm_ascend.ascend_forward_context": sys.modules[__name__],
    "vllm_ascend.quantization.utils": NS(get_dynamic_mx_quant_scale_alg=lambda config: None),
    "vllm_ascend.ops.fused_moe.moe_comm_method": NS(get_moe_comm_method=lambda route: route),
}):
    for draft in (None, cfg):
        idle = platform_hook(None, None, cfg, None, None)
        assert idle["moe_comm_type"] == MoECommType.ALLTOALL
        for high in (1, 191, 192, 193, 4096):
            counts = (0, 1, high, min(192, high))
            dp = NS(num_tokens_across_dp_cpu=NS(max=lambda: NS(item=lambda: max(counts))))
            for local in counts:
                result = platform_hook(None, None, cfg, dp, local)
                assert result["max_tokens_across_dp"] == high
                assert result["moe_comm_type"] == (MoECommType.FUSED_MC2 if high <= 192 else MoECommType.ALLTOALL)
                assert result["padded_num_tokens"] == (high + 3) // 4 * 4
print("Installed MRV2 platform hook uses DP maximum on active, idle and draft ranks")

_DSV41_PATHS = set()
_EXTRA_CTX = NS(use_mega_moe=False, moe_comm_method=object())
MoEWeights = NS
TokenDispatcherWithAllGather = TokenDispatcherWithAll2AllV = Mock
PrepareAndFinalizeWithMC2 = PrepareAndFinalizeWithAll2All = PrepareAndFinalizeWithAllGather = Mock()
_MoECommMethods = {}
torch = Mock(bfloat16="bf16")
kernel = torch.ops._C_ascend.dispatch_ffn_combine
maybe_record_event = Mock()
build_token_dispatch_input = Mock()
build_mlp_compute_input = Mock()
apply_moe_mlp = Mock(return_value=(Tensor(), None))
comm = "ops/fused_moe/moe_comm_method.py"
w4 = "quantization/methods/w4a8/w4a8.py"
# Register both shapes before dispatch, as the target and drafter do. Use
# the installed constructors and inherited flags, not a synthetic receiver.
extract(root / comm, "MoECommMethod", "MC2CommImpl", "AllGatherCommImpl", "AlltoAllCommImpl",
        "FusedMC2CommImpl", "FusedExpertsResult", "_moe_config_key", "get_moe_comm_method",
        "setup_moe_comm_method")
shapes = {}
for experts in (24, 8):
    moe = NS(num_local_experts=experts, num_experts=experts * 16, ep_size=16,
             experts_per_token=6 if experts == 24 else 3,
             swiglu_limit=10, swiglu_alpha=None, swiglu_beta=None)
    setup_moe_comm_method(moe, QuantType.W4A8)
    shapes[experts] = moe
    assert get_moe_comm_method(MoECommType.FUSED_MC2).moe_config is moe
scheme = type("Scheme", (), {key: method(w4, "AscendW4A8DynamicFusedMoEMethod", key)
                             for key in ("get_fused_mc2_weights", "_get_mlp_weights", "_get_mlp_scale_bias")})()
scheme.use_expert_weight_list = False
for experts in (24, 8):
    layer = NS(**{p + s: Tensor() for p in ("w13", "w2") for s in ("_weight", "_weight_scale", "_scale_bias")})
    payload = NS(layer=layer, hidden_states=Tensor(), topk_ids=object(), topk_weights=Mock(), routing=NS(mc2_mask=object()))
    moe = shapes[experts]
    op = get_moe_comm_method(MoECommType.FUSED_MC2, moe)
    regular = get_moe_comm_method(MoECommType.ALLTOALL, moe)
    assert op.moe_config is regular.moe_config is moe
    assert not op._dsv41_seen and not regular._dsv41_seen
    kernel.side_effect = RuntimeError("operator failed")
    try:
        op.fused_experts(payload, scheme)
    except RuntimeError as exc:
        assert str(exc) == "operator failed" and ("fused", experts) not in _DSV41_PATHS
    else:
        raise AssertionError("kernel error swallowed")
    kernel.side_effect = None
    op.fused_experts(payload, scheme)
    args = kernel.call_args.kwargs
    assert args["world_size"] == 16 and args["max_output_size"] == 65536
    assert args["x_active_mask"] is payload.routing.mc2_mask
    assert tuple(args[k] for k in ("weight1", "scale1", "weight2", "scale2")) == scheme._get_mlp_weights(layer)
    assert (args["bias1"], args["bias2"]) == scheme._get_mlp_scale_bias(layer)
    regular.fused_experts(payload, scheme)
    assert op._dsv41_seen and regular._dsv41_seen
    assert {("a2a", experts), ("fused", experts)} <= _DSV41_PATHS

worker = root / "worker/worker.py"
evidence, = (n for n in ast.walk(ast.parse(worker.read_text())) if isinstance(n, ast.If)
             and getattr(n.test, "id", None) == "DSV41_BOUNDED_MC2")
code = compile(ast.Module(body=[evidence], type_ignores=[]), str(worker), "exec")
ctx = dict(self=NS(parallel_config=NS(data_parallel_rank=3), available_kv_cache_memory_bytes=100.0),
           DSV41_BOUNDED_MC2=True, get_tp_group=lambda: NS(rank_in_group=2), npugraph_memory_bytes=5)
out = StringIO()
with patch.dict(sys.modules, {"vllm_ascend.ops.fused_moe.moe_comm_method": sys.modules[__name__]}), redirect_stdout(out):
    exec(code, ctx)
    _DSV41_PATHS.remove(("fused", 8))
    try:
        exec(code, ctx)
    except RuntimeError as exc:
        assert "incomplete" in str(exc)
    else:
        raise AssertionError("missing draft evidence accepted")
assert out.getvalue() == "DSV41_MC2 dp=3 tp=2 limit=192 fused=24,8 alltoall=24 kv_bytes=100 graph_bytes=5\n"
print("W4A8 weight identity, dispatch arguments, kernel error and startup evidence passed")
