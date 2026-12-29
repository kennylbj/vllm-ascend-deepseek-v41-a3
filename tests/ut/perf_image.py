"""Exercise installed methods and the actual vLLM whole-file predicate on CPU."""
import ast
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
from unittest.mock import Mock, patch

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file
from scripts import draft_audit

vllm = Path("/vllm-workspace/vllm/vllm")
ascend = draft_audit.MODELS.parent


def method(path, name, **env):
    tree = ast.parse(path.read_text())
    func, = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
    tree.body = [func]
    exec("from __future__ import annotations\n" + ast.unparse(tree), env)
    return env[name]


for present in (False, True):
    probe = Mock(return_value=False)
    check = method(vllm / "utils/import_utils.py", "has_torchcodec_image_decoding",
                   _has_module_spec=lambda name: present, _has_module=probe)
    assert not check() and probe.called == present

read = Mock(side_effect=lambda config, name: config[name])
dim = method(ascend / "attention/dsa_v41.py", "_model_dim", get_config_value=read)
for topk in (2048, 512):
    cfg = dict(index_topk=topk, head_dim=512, num_attention_heads=64, index_n_heads=32, index_head_dim=128)
    builder = SimpleNamespace(_v41_dims={}, vllm_config=SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=cfg)))
    for _ in range(4):
        assert {k: dim(builder, k) for k in cfg} == cfg
        assert dim(builder, "num_attention_heads") // 4 == 16
assert read.call_count == 10

draft, wkv = draft_audit.name_functions()
select = method(vllm / "model_executor/model_loader/weight_utils.py",
                "filter_safetensors_files_by_weight_name", safe_open=safe_open, logger=Mock())
hook = method(draft_audit.MODELS / "deepseek_v41/dspark.py", "is_unused_checkpoint_weight", os=os)
assert hook.fget(draft) is None
groups = {
    "mixed": {"layers.0.x", "head.weight", "embed.weight", "hc_head_fn", "hc_head_scale", "hc_head_base"},
    "unknown": {"vision.x", "layers.33.a"},
    "main": {"layers.0.attn.wkv.weight", "layers.1.ffn.experts.0.w1.scale"},
    "context": {"context_wkv_proj.weight_scale"},
    "draft": {f"mtp.{i}.attn.wkv.{suffix}" for i in range(3) for suffix in ("weight", "weight_scale")}
             | {"mtp.0.ffn.experts.0.w1.scale", "mtp.2.head.weight", "mtp.2.confidence_head.weight"},
}
assert draft_audit.audit(groups)[0] == 1
with patch.object(type(draft), "_unused_main_weight", staticmethod(lambda name: True)), \
     patch.object(draft_audit, "name_functions", return_value=(draft, wkv)):
    try:
        draft_audit.audit(groups)
    except ValueError:
        pass
    else:
        raise AssertionError("unsafe predicate passed audit")
with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, DSV41_VERIFIED_DRAFT="1"):
    files = {}
    for tag, group in groups.items():
        path = str(Path(tmp) / (tag + ".safetensors"))
        save_file({k: np.array([0], dtype=np.int8) for k in group}, path)
        files[path] = group
    keep = select(list(files), hook.fget(draft))
    assert [Path(p).stem for p in keep] == ["mixed", "unknown", "context", "draft"]
    before = list(draft_audit.inputs(draft, wkv, files))
    assert before == list(draft_audit.inputs(draft, wkv, {p: files[p] for p in keep}))
    assert [row[3] for row in before if row[3] is not None].count(2) == 2
print("DSpark shard mapping, builder dimensions and optional imports passed")
