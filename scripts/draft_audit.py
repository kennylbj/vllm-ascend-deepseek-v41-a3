"""Prove that every omitted 1214 shard has zero DSpark loader inputs.

Use only the installed release's pure name functions. No accelerator imports,
checkpoint code execution, or tensor allocation. The installer verifies the
source tree first. The original weight loading and stacking code is untouched.
"""
import ast
from pathlib import Path
import re
from types import SimpleNamespace

MODELS = Path("/vllm-workspace/vllm-ascend/vllm_ascend/models")


def name_functions():
    src = MODELS / "deepseek_v41/dspark.py"
    tree = ast.parse(src.read_text())
    cls = next(c for c in tree.body if getattr(c, "name", "") == "DSparkDeepseekV41ForCausalLM")
    methods = {"_remap_dspark_name", "_remap_checkpoint_name", "_unused_main_weight"}
    cls.bases = []
    cls.body = [m for m in cls.body if getattr(m, "name", "") in methods]
    cls.decorator_list = []
    tree.body = [cls]
    namespace = {"re": re}
    exec(compile(tree, str(src), "exec"), namespace)
    draft = namespace[cls.name]()
    draft.config = SimpleNamespace(num_hidden_layers=40)
    draft.model = SimpleNamespace(num_dspark_layers=3)
    v4 = ast.parse((MODELS / "deepseek_v4/dspark.py").read_text())
    pattern = next(n.value.args[0] for n in v4.body if isinstance(n, ast.Assign)
                   and getattr(n.targets[0], "id", "") == "_CONTEXT_WKV_RE")
    return draft, re.compile(ast.literal_eval(pattern))


def inputs(draft, wkv, names):
    """(shard, key, remapped parameter, packed WKV shard).

    Retain both possible head/embedding consumers, including no-rotation.
    Equality here also preserves downstream expert and stacked mappings.
    """
    for shard, keys in names.items():
        for key in keys:
            if key in ("embed.weight", "head.weight", "hc_head_fn", "hc_head_base", "hc_head_scale"):
                dest = {"embed.weight": "model.embed_tokens.weight", "head.weight": "lm_head.weight"}.get(
                    key, "model." + key)
            else:
                dest = draft._remap_dspark_name(key)
            if dest:
                yield shard, key, dest, None
            match = wkv.fullmatch(key)
            if match and int(match[1]) < draft.model.num_dspark_layers:
                yield shard, key, "model.context_wkv_proj." + match[2], int(match[1])


def audit(names):
    draft, wkv = name_functions()
    kept = {shard: keys for shard, keys in names.items()
            if not keys or not all(map(draft._unused_main_weight, keys))}
    before = list(inputs(draft, wkv, names))
    if not before or before != list(inputs(draft, wkv, kept)):
        raise ValueError("draft input mapping differs or is empty")
    if {row[3] for row in before if row[3] is not None} != {0, 1, 2}:
        raise ValueError("missing packed WKV inputs")
    return len(names) - len(kept), len(before)
