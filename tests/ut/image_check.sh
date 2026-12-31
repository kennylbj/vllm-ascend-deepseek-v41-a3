#!/usr/bin/env bash
# Run only in the disposable, network-isolated layer created by make image-test.
set -euo pipefail
[ "$PWD" = /check ] && [ -e /.dockerenv ] && [ "$DSV41_ROOTFS" = / ] || exit 2
target=/vllm-workspace/vllm/vllm/tokenizers/deepseek_v41_encoding.py
patches() { bash scripts/apply_patches.sh "$@"; }
patches check
patches apply
patches apply
patches verify
cp "$target" /tmp/patched
echo '# injected drift' >> "$target"
if patches verify; then exit 1; fi
cp /tmp/patched "$target"
patches revert --force
for dir in vllm vllm-ascend; do
  git -C "/vllm-workspace/$dir" diff --exit-code --quiet -- "${dir//-/_}"
done
cp "$target" /tmp/original
echo '# unexpected source' >> "$target"
if patches apply; then exit 1; fi
git -C /vllm-workspace/vllm-ascend diff --exit-code --quiet -- vllm_ascend
cp /tmp/original "$target"
patches apply
patches verify
python3 scripts/lib/compatibility.py --mc2
python3 -m tests.ut.dsa_builders
python3 -m tests.ut.bounded_mc2
python3 -m tests.ut.runtime_evidence
TORCH_DEVICE_BACKEND_AUTOLOAD=0 ATEN_CPU_CAPABILITY=default python3 -m tests.ut.perf_image
source scripts/common.sh
source scripts/kv_offload.sh
dsv41_kv_meta_config > /tmp/meta.conf
dsv41_kv_local_config > /tmp/client.conf
test "$DSV41_KV_POOL_GIB" = 256
dsv41_kv_local_config "$DSV41_KV_POOL_GIB" > /tmp/provider.conf
python3 - <<'PY'
import ast, json, os, re, subprocess
from pathlib import Path

root = Path("/vllm-workspace/vllm-ascend/vllm_ascend")
# Ascend rejects unknown keys at runtime. Check the exact dataclass fields
# shipped in this release, including the factory-consumed FlashComm1 option.
source = ast.parse((root / "ascend_config.py").read_text())
fields = {cls.name: {n.target.id for n in cls.body if isinstance(n, ast.AnnAssign)
                     and isinstance(n.target, ast.Name)}
          for cls in source.body if isinstance(cls, ast.ClassDef)}
factory_keys = next(n.value for n in ast.walk(source) if isinstance(n, ast.Assign)
                    and any(getattr(t, "id", "") == "_NON_USER_INPUT_KEYS" for t in n.targets))
assert "enable_flashcomm1" in [n.value for n in factory_keys.elts if isinstance(n, ast.Constant)]
argv = subprocess.check_output(["bash", "scripts/serve.sh", "print-args"], text=True,
                               env=dict(os.environ, DSV41_RUNTIME="docker", DSV41_LB_MODE="external",
                                        DSV41_KV_OFFLOAD="1")).splitlines()
def config(name):
    return json.loads(argv[argv.index("--" + name) + 1])

extra = config("additional-config")
assert extra.pop("enable_flashcomm1") is False
assert set(extra) <= fields["AscendConfig"]
assert set(extra["ascend_compilation_config"]) <= fields["AscendCompilationConfig"]
assert not any(extra["ascend_compilation_config"].values())
assert config("kv-events-config")["endpoint"] == "tcp://*:5557"
assert config("speculative-config")["num_speculative_tokens"] == 5
assert config("engram-config") == {"cpu_offload": True, "dp_shared_memory": True}
grid = config("compilation-config")["cudagraph_capture_sizes"]
assert grid == sorted(set(grid)) and len(grid) == 37 and grid[-1] == 32 * 6
print("Ascend field names and requested graph, KV events and Engram settings passed")

src = root / "distributed/kv_transfer/kv_pool/ascend_store/backend/memcache_backend.py"
tree = ast.parse(src.read_text())
# Run the release validator without importing the NPU backend.
tree.body = [node for node in tree.body if (
    isinstance(node, ast.Assign) and any(getattr(n, "id", "").startswith(("_MEMCACHE_", "_ZERO_SIZE"))
                                         for n in node.targets)
    or getattr(node, "name", "") in {"validate_standalone_memcache_worker_config",
                                     "read_memcache_local_settings"})]
exec(compile(tree, str(src), "exec"))
os.environ["MMC_LOCAL_CONFIG_PATH"] = "/tmp/client.conf"
validate_standalone_memcache_worker_config()
for n in (8, 16, 128, 256):
    os.environ["MMC_LOCAL_CONFIG_PATH"] = "/tmp/provider.conf"
    Path("/tmp/provider.conf").write_text(Path("/tmp/client.conf").read_text().replace(
        "local_service.dram.size = 0GB", f"local_service.dram.size = {n}GB"))
    try:
        validate_standalone_memcache_worker_config()
    except ValueError:
        continue
    raise AssertionError(n)
print("release validator accepted worker, rejected 8/16/128/256 GB")
PY
MMC_META_CONFIG_PATH=/tmp/meta.conf python3 -c 'from memcache_hybrid import MetaService; MetaService.main()' &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
for i in {1..60}; do
  if dsv41_kv_capacity 0; then break; fi
  sleep 1
done
kill -0 "$pid"
dsv41_kv_capacity 0
if dsv41_kv_capacity "$DSV41_KV_POOL_GIB"; then exit 1; fi
echo 'Loopback MetaService passed'

python3 -m tests.ut.cutover_http
