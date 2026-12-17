#!/usr/bin/env bash
# shellcheck shell=bash
# Shared by serve, doctor and watchdog. STOP/STATUS never depend on tuning.
dsv41_configure_performance() {
  local key name value
  : "${DSV41_PERF_PROFILE:=optimized}"
  : "${DSV41_RENDERER_NUM_WORKERS:=4}"
  : "${DSV41_STATIC_STARTUP_TIMEOUT:=7200}"
  : "${DSV41_STATIC_KERNEL_FAST_RELOAD:=1}"
  : "${DSV41_KV_BLOCK_ALIGNMENT:=64}"
  : "${DSV41_DECODE_BUCKETS:=32}"
  case "$DSV41_STATIC_KERNEL_FAST_RELOAD" in
    0|1) ;;
    *) echo "DSV41_STATIC_KERNEL_FAST_RELOAD 仅支持 0 或 1" >&2; return 1 ;;
  esac
  case "$DSV41_KV_BLOCK_ALIGNMENT" in
    0|64) ;;
    *) echo "DSV41_KV_BLOCK_ALIGNMENT 仅支持 0 或 64" >&2; return 1 ;;
  esac
  case "$DSV41_DECODE_BUCKETS" in
    15|32) ;;
    *) echo "DSV41_DECODE_BUCKETS 仅支持 15 或 32" >&2; return 1 ;;
  esac
  case "$DSV41_PERF_PROFILE" in
    optimized) ;;
    baseline) DSV41_RENDERER_NUM_WORKERS=1; DSV41_DECODE_BUCKETS=32 ;;
    *) echo "DSV41_PERF_PROFILE 仅支持 optimized 或 baseline" >&2; return 1 ;;
  esac
  if ! [[ "$DSV41_RENDERER_NUM_WORKERS" =~ ^[1-9][0-9]*$ && "$DSV41_STATIC_STARTUP_TIMEOUT" =~ ^[1-9][0-9]*$ ]]; then
    echo "DSV41_RENDERER_NUM_WORKERS 和 DSV41_STATIC_STARTUP_TIMEOUT 必须是正整数" >&2
    return 1
  fi
  case "$DSV41_ORIGINAL_PATCHES" in
    0|1) ;;
    *) echo "DSV41_ORIGINAL_PATCHES 仅支持 0 或 1" >&2; return 1 ;;
  esac
  if [ "$DSV41_ORIGINAL_PATCHES" = 1 ] && [ "$DSV41_PERF_PROFILE" != baseline ]; then
    echo "原始补丁序列只能与 baseline 一起使用" >&2
    return 1
  fi
  DSV41_PERF_SUMMARY="profile=$DSV41_PERF_PROFILE renderer=$DSV41_RENDERER_NUM_WORKERS original_patches=$DSV41_ORIGINAL_PATCHES"
  for key in STATIC_KERNEL DSA_METADATA_OPT TRITON_SLOT_MAPPING SLOT_MAPPING_SCALAR \
             ROPE_INDEX_SELECT QNORM_QUANT_FUSION ENGRAM_WKV_TP; do
    name="DSV41_$key"
    value=${!name-1}
    if [ "$DSV41_PERF_PROFILE" = baseline ]; then value=0; fi
    case "$value" in
      0|1) ;;
      *) echo "$name 仅支持 0 或 1" >&2; return 1 ;;
    esac
    if [ "$key" = SLOT_MAPPING_SCALAR ] && [ "$DSV41_TRITON_SLOT_MAPPING" = 0 ]; then
      value=0
    fi
    export "$name=$value"
    if [ "$key" != STATIC_KERNEL ]; then export "VLLM_ASCEND_V41_$key=$value"; fi
    DSV41_PERF_SUMMARY+=" $key=$value"
  done
  if [ "$DSV41_STATIC_KERNEL" != 1 ] || [ "${VLLM_DISABLE_COMPILE_CACHE:-0}" = 1 ]; then
    DSV41_STATIC_KERNEL_FAST_RELOAD=0
    DSV41_KV_BLOCK_ALIGNMENT=0
  fi
  if [ -f "$DSV41_STATE_DIR/static-kernel/disable-fast-reload" ]; then
    DSV41_STATIC_KERNEL_FAST_RELOAD=0
  fi
  # Switching reload on/off must preserve the native .run directory.
  DSV41_PERF_SUMMARY+=" KV_BLOCK_ALIGNMENT=$DSV41_KV_BLOCK_ALIGNMENT"
  export DSV41_KV_BLOCK_ALIGNMENT
  export VLLM_ASCEND_STATIC_KERNEL_FAST_RELOAD="$DSV41_STATIC_KERNEL_FAST_RELOAD"
}

# npugraph_ex stores static_kernel_compile_outputs relative to the process cwd.
# Use a per-configuration directory, independent of the shared /root/.cache.
dsv41_static_workdir() {
  local key
  key=$("$PY" - "$DSV41_ROOTFS/vllm-workspace" "$DSV41_MODEL" "$DSV41_INSTANCE_ID" \
    "$DSV41_IMAGE" "${DSV41_IMAGE_ID:-$DSV41_ROOTFS}" "$CANN" "$DSV41_PERF_SUMMARY" \
    "$DSV41_TP" "$DSV41_DP" "$DSV41_ENABLE_EXPERT_PARALLEL" "$DSV41_BLOCK_SIZE" \
    "$DSV41_MAX_NUM_SEQS" "$DSV41_MAX_MODEL_LEN" "$DSV41_MAX_NUM_BATCHED_TOKENS" \
    "$DSV41_ENABLE_PREFIX_CACHING" "$DSV41_PREFIX_CACHE_RETENTION_INTERVAL" \
    "$DSV41_HCCL_OP_EXPANSION_MODE" "$DSV41_HCCL_BUFFSIZE" "$DSV41_LB_MODE" \
    "$COMP_JSON" "$SPEC_JSON" "$ADDITIONAL_JSON" "$DSV41_KV_OFFLOAD" "$DSV41_EXTRA_SERVE_ARGS" \
    "$DSV41_GPU_MEM_UTIL" <<'PY'
import hashlib
import sys
from pathlib import Path

h = hashlib.sha256()
for arg in sys.argv[2:]:
    h.update(arg.encode() + b"\0")
# Both installation manifests have just been verified. They include the
# ordered patch digests, source revision and hashes of deployed files.
for name in ("vllm", "vllm-ascend"):
    h.update((Path(sys.argv[1]) / name / ".patches-applied.d/manifest.json").read_bytes())
model = Path(sys.argv[2])
h.update((model / "config.json").read_bytes())
for path in sorted(model.glob("*.safetensors*")):
    stat = path.stat()
    h.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}\0".encode())
print(h.hexdigest()[:24])
PY
  ) || return 1
  [[ "$key" =~ ^[0-9a-f]{24}$ ]] || return 1
  DSV41_STATIC_DIR="$DSV41_STATE_DIR/static-kernel/$key"
  mkdir -p "$DSV41_STATIC_DIR" || return 1
  [ -w "$DSV41_STATIC_DIR" ] || return 1
  export VLLM_ASCEND_STATIC_KERNEL_INSTALL_CACHE_DIR="$DSV41_STATIC_DIR/static_kernel_install_cache"
  export TRITON_CACHE_DIR="$DSV41_STATIC_DIR/triton"
  export NUMBA_CACHE_DIR="$DSV41_STATIC_DIR/numba"
  mkdir -p "$TRITON_CACHE_DIR" "$NUMBA_CACHE_DIR"
}
