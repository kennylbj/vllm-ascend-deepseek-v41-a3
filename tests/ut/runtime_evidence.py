"""Execute the diagnostic branch from the installed patch without NPU imports."""
import ast
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

source = Path("/vllm-workspace/vllm/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py")
tree = ast.parse(source.read_text())
branch, = (n for n in ast.walk(tree) if isinstance(n, ast.If)
           and "_dsv41_reported" in ast.unparse(n.test))
code = compile(ast.Module(body=[branch], type_ignores=[]), str(source), "exec")
cfg = SimpleNamespace(scheduler_config=SimpleNamespace(async_scheduling=True,
                      disable_hybrid_kv_cache_manager=False),
                      cache_config=SimpleNamespace(swa_bounded_replay=False))
worker = SimpleNamespace(dp_rank=1, vllm_config=cfg, speculative_config=SimpleNamespace(
                         use_dspark=lambda: True, num_speculative_tokens=5))
out = StringIO()
fake = SimpleNamespace(get_tensor_model_parallel_rank=lambda: 2)
with patch.dict("sys.modules", {"vllm.distributed.parallel_state": fake}), redirect_stdout(out):
    for dummy, profile in ((True, False), (False, True), (False, False), (False, False)):
        exec(code, dict(self=worker, dummy_run=dummy, is_profile=profile))
        if dummy or profile:
            assert not out.getvalue()
assert out.getvalue() == "DSV41_DRAFT_FULL dp=1 tp=2 async=True hma=True swa=False k=5\n"
print("DSpark runtime evidence branch passed")
