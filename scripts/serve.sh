#!/usr/bin/env bash
# =============================================================================
# serve.sh — start / stop / inspect the DeepSeek-V4.1-Flash server (1214 W4A8 / 1017 W8A8)
#
# Production configuration baked in:
#   * vLLM Ascend v0.34.0rc1 (DSV41_RUNTIME=docker container; the native rootfs
#     path has not been validated on this version)
#   * DP4 / TP4 on one 8-card A3 node (16 dies), expert parallel
#   * DSpark speculative decoding (K=5)
#   * FULL_DECODE_ONLY ACL graph with 6N-sized buckets
#   * 360448-token context (DSV41_MAX_MODEL_LEN), prefix caching with sparse
#     sliding-window checkpoints (DSV41_PREFIX_CACHE_RETENTION_INTERVAL=4096),
#     engram CPU offload / DP shared memory, prompt_tokens_details in usage
#   * optional Bearer-token authentication (--api-key)
#
# Usage:
#   bash scripts/serve.sh                 # start in background
#   bash scripts/serve.sh run             # start in foreground (debug)
#   STOP=1 bash scripts/serve.sh          # stop this deployment (never other NPU jobs)
#   STATUS=1 bash scripts/serve.sh        # show status / readiness
#
# With DSV41_RUNTIME=docker the start path re-executes itself inside the
# container (scripts/container.sh); STOP/STATUS always run on the host.
# Prefer scripts/watchdog.sh for unattended operation.
# =============================================================================
set -Eeuo pipefail

SELF_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=common.sh
. "$SELF_DIR/common.sh"
# shellcheck source=kv_offload.sh
. "$SELF_DIR/kv_offload.sh"

# ---- tunables (override via environment or config/*.env) --------------------
: "${DSV41_MAX_MODEL_LEN:=360448}"                # 2816 x 128 (block-aligned)
: "${DSV41_MAX_NUM_BATCHED_TOKENS:=4096}"        # DP+EP lockstep: smaller prefill chunk = shorter decode stall
: "${DSV41_MAX_NUM_SEQS:=32}"
: "${DSV41_GPU_MEM_UTIL:=0.92}"
: "${DSV41_BLOCK_SIZE:=128}"
: "${DSV41_SPEC_TOKENS:=5}"
: "${DSV41_USE_V2:=1}"
: "${DSV41_ENABLE_PREFIX_CACHING:=1}"
# Tokens between retained sliding-window checkpoints: 0 or a multiple of the block
# size. None keeps every checkpoint (dense; far fewer conversations stay cached).
: "${DSV41_PREFIX_CACHE_RETENTION_INTERVAL:=4096}"
: "${DSV41_ENABLE_EXPERT_PARALLEL:=1}"
: "${DSV41_ENABLE_PROMPT_TOKENS_DETAILS:=1}"    # usage.prompt_tokens_details.cached_tokens
: "${DSV41_OFFLINE:=1}"                         # never reach out to model hubs / usage-stat servers
: "${DSV41_SAFETENSORS_LOAD_STRATEGY:=lazy}"
: "${DSV41_LOADER_THREADS:=128}"
: "${DSV41_ENGINE_READY_TIMEOUT_S:=36000}"
: "${DSV41_HCCL_BUFFSIZE:=${HCCL_BUFFSIZE:-1024}}"
: "${DSV41_HCCL_OP_EXPANSION_MODE:=AIV}"
: "${DSV41_TOKENIZER_MODE:=deepseek_v41}"
: "${DSV41_REASONING_PARSER:=deepseek_v41}"
: "${DSV41_TOOL_CALL_PARSER:=deepseek_v41}"
DEFAULT_GRAPH_SIZES=1,2,4,6,8,12,16,18,24,30,32,40,48,54,56,64,72,78,80,88,96,102,104,112,120,126,128,136,144,150,152,160,168,174,176,184,192
: "${DSV41_CUDAGRAPH_SIZES:=$DEFAULT_GRAPH_SIZES}"
: "${DSV41_EXTRA_SERVE_ARGS:=}"

: "${DSV41_LB_MODE:=internal}"                 # internal | external
: "${DSV41_DP_BASE_PORT:=$((DSV41_PORT + 1))}"  # rank0 port (external mode)
: "${DSV41_DP_SUPERVISOR_PORT:=$((DSV41_PORT - 1))}"
: "${DSV41_KV_EVENTS:=1}"
: "${DSV41_KV_EVENTS_BASE_PORT:=5557}"
: "${DSV41_ROUTER_SCRIPT:=$SELF_DIR/prefix_router.py}"
: "${DSV41_ROUTER_LOG:=$DSV41_RESULTS/router.log}"
: "${DSV41_ROUTER_MAX_SKEW:=8}"
# cost (default): score ranks in tokens - uncached prompt + queued prefill + KV saturation.
# legacy: longest prefix wins unless the active-request gap exceeds DSV41_ROUTER_MAX_SKEW.
: "${DSV41_ROUTER_POLICY:=cost}"
: "${DSV41_ROUTER_KV_HIGH:=0.90}"               # KV usage (0-1) at which a rank counts as saturated
: "${DSV41_ROUTER_SAT_PENALTY:=32768}"          # tokens added to a saturated / queueing rank's score
: "${DSV41_ROUTER_PREFILL_WEIGHT:=0.5}"         # weight of prompt tokens already queued for prefill
: "${DSV41_ROUTER_LOAD_INTERVAL:=2}"            # seconds between /metrics scrapes (0 disables)

RUN_ID="dsv41rc1-$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$DSV41_RESULTS/serve_${RUN_ID}.log"

stop_router() {
  local pid
  pid=$(dsv41_find_router_pid || true)
  if [ -n "$pid" ]; then
    echo "[serve] 停止 router pid=$pid"
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 10); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -9 "$pid" 2>/dev/null || true
  fi
  rm -f "$DSV41_ROUTER_PID_FILE"
}

start_router() {
  local i
  local -a rargs=(--listen "$DSV41_PORT" --host "$DSV41_HOST" --model "$DSV41_SERVED_NAME"
    --block-size "$DSV41_BLOCK_SIZE" --max-skew "$DSV41_ROUTER_MAX_SKEW"
    --policy "$DSV41_ROUTER_POLICY" --kv-high "$DSV41_ROUTER_KV_HIGH"
    --sat-penalty "$DSV41_ROUTER_SAT_PENALTY" --prefill-weight "$DSV41_ROUTER_PREFILL_WEIGHT"
    --load-interval "$DSV41_ROUTER_LOAD_INTERVAL")
  for i in $(seq 0 $((DSV41_DP - 1))); do
    rargs+=(--upstream "http://127.0.0.1:$((DSV41_DP_BASE_PORT + i))")
    if [ "$DSV41_KV_EVENTS" = "1" ]; then
      rargs+=(--kv-events "tcp://127.0.0.1:$((DSV41_KV_EVENTS_BASE_PORT + i))")
    fi
  done
  if [ -f "$DSV41_ROUTER_LOG" ] && [ "$(stat -c%s "$DSV41_ROUTER_LOG" 2>/dev/null || echo 0)" -gt 10485760 ]; then
    mv -f "$DSV41_ROUTER_LOG" "$DSV41_ROUTER_LOG.1"
  fi
  echo "[serve] 启动 prefix-aware router: 0.0.0.0:$DSV41_PORT -> $(for i in $(seq 0 $((DSV41_DP - 1))); do printf 'rank%d=127.0.0.1:%d ' "$i" "$((DSV41_DP_BASE_PORT + i))"; done)"
  nohup "$PY" "$DSV41_ROUTER_SCRIPT" "${rargs[@]}" >> "$DSV41_ROUTER_LOG" 2>&1 &
  echo $! > "$DSV41_ROUTER_PID_FILE"
  echo "[serve] router pid=$(cat "$DSV41_ROUTER_PID_FILE") 日志=$DSV41_ROUTER_LOG"
}

# ---- stop / status ---------------------------------------------------------
if [ "${STOP:-0}" = "1" ]; then
  pid=$(dsv41_find_serve_pid || true)
  if [ -n "$pid" ]; then
    echo "[serve] 停止 pid=$pid"
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 2
    done
    kill -9 "$pid" 2>/dev/null || true
  else
    echo "[serve] 无运行实例"
  fi
  stop_router
  dsv41_cleanup_residual
  echo "[serve] 已停"
  exit 0
fi

if [ "${STATUS:-0}" = "1" ]; then
  pid=$(dsv41_find_serve_pid || true)
  rpid=$(dsv41_find_router_pid || true)
  if [ -n "$pid" ]; then
    echo "[serve] vLLM/DP supervisor 运行中 pid=$pid ($(ps -o etime= -p "$pid" 2>/dev/null | tr -d ' '))"
  else
    echo "[serve] vLLM 未运行"
  fi
  if [ "$DSV41_LB_MODE" = "external" ]; then
    if [ -n "$rpid" ]; then
      echo "[serve] router 运行中 pid=$rpid"
    else
      echo "[serve] router 未运行"
    fi
  fi
  curl -s --noproxy '*' --max-time 5 "http://127.0.0.1:$DSV41_PORT/health" \
    -o /dev/null -w "health: HTTP %{http_code}\n" 2>/dev/null || echo "health: 不可达"
  exit 0
fi

# ---- container runtime hand-off ----------------------------------------------
# Everything below needs the image's Python / CANN, so with DSV41_RUNTIME=docker
# it runs inside the container (no-op on the native runtime or when already inside).
if [ "$DSV41_RUNTIME" = docker ] && ! dsv41_in_container && [ "${ROUTER_RESTART:-0}" != 1 ]; then
  docker_bin=${DSV41_DOCKER_BIN:-docker}
  DSV41_IMAGE_ID=$("$docker_bin" inspect -f '{{.Image}}' "$DSV41_CONTAINER")
  if [ -z "$DSV41_IMAGE_ID" ] || [ "$DSV41_IMAGE_ID" != "$("$docker_bin" image inspect -f '{{.Id}}' "$DSV41_IMAGE")" ]; then
    echo "[serve] 容器与配置的镜像不一致，请核对后重建容器" >&2
    exit 1
  fi
  export DSV41_IMAGE_ID
fi
dsv41_reexec_in_container "$SELF_DIR/serve.sh" "$@"

# Keep relative native model paths valid when the engine enters its compile directory.
if [[ "$DSV41_MODEL" != /* ]]; then DSV41_MODEL="$PWD/$DSV41_MODEL"; fi

# ---- preflight -------------------------------------------------------------
dsv41_unset_proxy
mkdir -p "$DSV41_RESULTS" "$DSV41_PID_DIR"

# DSV41_ROOTFS=/ (container runtime) must not produce "//usr/local/..." paths.
RFS=${DSV41_ROOTFS%/}

PYTHON_HOME_DIR=${DSV41_PYTHONHOME:-$(find "$RFS/usr/local" -maxdepth 1 -type d -name 'python3.12*' 2>/dev/null | sort -V | tail -1)}
CANN=${DSV41_CANN_HOME:-$(find "$RFS/usr/local/Ascend" -maxdepth 1 -type d -name 'cann-*' 2>/dev/null | sort -V | tail -1)}
PY="$PYTHON_HOME_DIR/bin/python3.12"

if [ -z "$PYTHON_HOME_DIR" ] || [ ! -x "$PY" ]; then
  echo "[serve] ❌ 找不到 rootfs Python: ${PYTHON_HOME_DIR:-<none>}/bin/python3.12" >&2
  echo "[serve]    先运行: bash scripts/setup_rootfs.sh；或设置 DSV41_PYTHONHOME" >&2
  exit 1
fi
if [ -z "$CANN" ] || [ ! -d "$CANN" ]; then
  echo "[serve] ❌ 找不到 CANN 目录: ${CANN:-<none>}" >&2
  echo "[serve]    设置 DSV41_CANN_HOME 指向 rootfs 内的 cann-* 目录" >&2
  exit 1
fi
if [ ! -f "$DSV41_MODEL/config.json" ]; then
  echo "[serve] ❌ 找不到模型: $DSV41_MODEL/config.json" >&2
  echo "[serve]    设置 DSV41_MODEL 指向 DeepSeek-V4.1-Flash 1214 W4A8 或 1017 W8A8 权重目录" >&2
  exit 1
fi

# Refuse to silently start a second instance on the same node.
# (DSV41_PROBE=1 only imports the stack and exits, so it may run next to a live server.)
if [ "${DSV41_ALLOW_MULTI:-0}" != "1" ] && [ "${ROUTER_RESTART:-0}" != "1" ] && [ "${DSV41_PROBE:-0}" != "1" ]; then
  existing=$(dsv41_find_serve_pid || true)
  if [ -n "$existing" ]; then
    echo "[serve] ❌ 端口 $DSV41_PORT 上已有 vLLM 实例 (pid=$existing)" >&2
    echo "[serve]    先 STOP=1 bash scripts/serve.sh；确实要多实例请设 DSV41_ALLOW_MULTI=1" >&2
    exit 1
  fi
  if command -v ss >/dev/null 2>&1 && ss -ltn 2>/dev/null | grep -qE ":${DSV41_PORT}([^0-9]|$)"; then
    echo "[serve] ❌ 端口 $DSV41_PORT 已被其它进程占用:" >&2
    ss -ltnp 2>/dev/null | grep -E ":${DSV41_PORT}([^0-9]|$)" >&2 || true
    exit 1
  fi
  if ! command -v ss >/dev/null 2>&1 && command -v netstat >/dev/null 2>&1 \
     && netstat -tln 2>/dev/null | grep -qE ":${DSV41_PORT}([^0-9]|$)"; then
    echo "[serve] ❌ 端口 $DSV41_PORT 已被其它进程占用:" >&2
    netstat -tlnp 2>/dev/null | grep -E ":${DSV41_PORT}([^0-9]|$)" >&2 || true
    exit 1
  fi
fi

if [ "${DSV41_ALLOW_MULTI:-0}" != "1" ] && [ "${ROUTER_RESTART:-0}" != "1" ] && [ "${DSV41_PROBE:-0}" != "1" ] && [ "$DSV41_LB_MODE" = "external" ]; then
  for p in "$DSV41_DP_SUPERVISOR_PORT" $(seq "$DSV41_DP_BASE_PORT" $((DSV41_DP_BASE_PORT + DSV41_DP - 1))); do
    busy=0
    if command -v ss >/dev/null 2>&1; then
      ss -ltn 2>/dev/null | grep -qE ":${p}([^0-9]|$)" && busy=1
    elif command -v netstat >/dev/null 2>&1; then
      netstat -tln 2>/dev/null | grep -qE ":${p}([^0-9]|$)" && busy=1
    fi
    if [ "$busy" = 1 ]; then
      echo "[serve] ❌ external 模式端口 $p 已被占用" >&2
      exit 1
    fi
  done
fi

# Warn (do not silently disable auth) when the server would be unauthenticated.
if [ -z "$DSV41_API_KEY" ]; then
  echo "[serve] ⚠ 未设置 DSV41_API_KEY：服务将不带鉴权，请仅在可信网络内使用" >&2
fi

# ---- process environment ---------------------------------------------------
unset NPU_VISIBLE_DEVICES ASCEND_VISIBLE_DEVICES 2>/dev/null || true

export VLLM_ENGINE_READY_TIMEOUT_S="$DSV41_ENGINE_READY_TIMEOUT_S"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE="$DSV41_HCCL_BUFFSIZE"
export HCCL_OP_EXPANSION_MODE="$DSV41_HCCL_OP_EXPANSION_MODE"
# v0.34.0 has only Model Runner V2.
if [ "$DSV41_USE_V2" != "1" ]; then
  echo "[serve] ❌ DSV41_USE_V2=$DSV41_USE_V2 不再支持：v0.34.0rc1 只有 Model Runner V2" >&2
  exit 1
fi

# Air-gapped nodes: the model is a local directory; stop transformers / hub /
# vLLM from probing the internet (each probe otherwise waits for a timeout).
if [ "$DSV41_OFFLINE" = "1" ]; then
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
  export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
fi

# Tag every process launched below (server, workers, router). Cleanup and
# kill_vllm.sh only touch tagged processes, never other vLLM/NPU jobs on the node.
export DSV41_PROC_TAG="$DSV41_INSTANCE_ID"

# ---- rootfs Python + CANN --------------------------------------------------
export PYTHONHOME="$PYTHON_HOME_DIR"
export PYTHONPATH="$RFS/vllm-workspace/vllm-ascend:$RFS/vllm-workspace/vllm"
# Use the concrete cann-<version> directory, not the ascend-toolkit/latest symlink:
# the driver performs a host-path check that fails through the symlink.
export ASCEND_HOME_PATH="$CANN"
export ASCEND_TOOLKIT_HOME="$CANN"
export ASCEND_OPP_PATH="$CANN/opp"
export ASCEND_AICPU_PATH="$CANN"
export LD_LIBRARY_PATH="$CANN/lib64:$CANN/lib64/plugin/opskernel:$CANN/lib64/plugin/nnengine:$CANN/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:$RFS/usr/local/Ascend/driver/lib64:$RFS/usr/local/Ascend/driver/lib64/common:$RFS/usr/local/Ascend/driver/lib64/driver:$RFS/usr/local/lib:${LD_LIBRARY_PATH:-}"
export PATH="$CANN/bin:$PYTHON_HOME_DIR/bin:${PATH:-}"
export PYTHONPATH="$CANN/python/site-packages:$PYTHONPATH"

# shellcheck source=performance.sh
. "$SELF_DIR/performance.sh"
dsv41_configure_performance

# Environment probe:  DSV41_PROBE=1 bash scripts/serve.sh
# Imports the stack with the exact serving environment (rootfs/container Python,
# CANN, host driver libs), prints versions and the visible NPU count, and exits.
if [ "${DSV41_PROBE:-0}" = "1" ]; then
  exec "$PY" -c '
import torch, torch_npu
print("torch", torch.__version__, "torch_npu", torch_npu.__version__)
print("npu_count", torch.npu.device_count())
import vllm, vllm_ascend
from vllm_ascend.device.device_config import get_ascend_device_type
print("Ascend profile", get_ascend_device_type().name)
print("static kernel reselect", callable(getattr(torch_npu.npu, "_aclnn_reselect_static_kernel_with_path", None)))
print("vllm", vllm.__version__, "vllm_ascend", getattr(vllm_ascend, "__version__", "?"))
'
fi

# ---- compose arguments -----------------------------------------------------
SPEC_JSON=$(printf '{"num_speculative_tokens":%s,"method":"dspark","enforce_eager":false}' "$DSV41_SPEC_TOKENS")
COMP_JSON=$(printf '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[%s]}' "$DSV41_CUDAGRAPH_SIZES")
if [ "$DSV41_DECODE_BUCKETS" = 15 ]; then
  if [ "$DSV41_CUDAGRAPH_SIZES" != "$DEFAULT_GRAPH_SIZES" ] || [ "$DSV41_MAX_NUM_SEQS" != 32 ]; then
    echo "[serve] 15 桶要求 max_num_seqs=32，不能同时指定自定义 token 桶" >&2
    exit 1
  fi
  COMP_JSON='{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,8,10,12,14,16,20,24,28,32]}'
fi
LOADER_JSON=$(printf '{"enable_multithread_load":true,"num_threads":%s}' "$DSV41_LOADER_THREADS")
static=false
[ "$DSV41_STATIC_KERNEL" = 1 ] && static=true
ADDITIONAL_JSON='{"enable_cpu_binding":true,"ascend_compilation_config":{"enable_npugraph_ex":false,"enable_super_kernel":false,"enable_static_kernel":'"$static"'},"multistream_overlap_shared_expert":true}'
ENGRAM_JSON='{"cpu_offload":true,"dp_shared_memory":true}'

ARGS=(
  serve "$DSV41_MODEL"
  --host "$DSV41_HOST"
  --renderer-num-workers "$DSV41_RENDERER_NUM_WORKERS"
  --max-model-len "$DSV41_MAX_MODEL_LEN"
  --max-num-batched-tokens "$DSV41_MAX_NUM_BATCHED_TOKENS"
  --served-model-name "$DSV41_SERVED_NAME"
  --gpu-memory-utilization "$DSV41_GPU_MEM_UTIL"
  --max-num-seqs "$DSV41_MAX_NUM_SEQS"
  --tensor-parallel-size "$DSV41_TP"
  --tokenizer-mode "$DSV41_TOKENIZER_MODE"
  --reasoning-parser "$DSV41_REASONING_PARSER"
  --tool-call-parser "$DSV41_TOOL_CALL_PARSER"
  --enable-auto-tool-choice
  --safetensors-load-strategy "$DSV41_SAFETENSORS_LOAD_STRATEGY"
  --model-loader-extra-config "$LOADER_JSON"
  --quantization ascend
  --block-size "$DSV41_BLOCK_SIZE"
  --compilation-config "$COMP_JSON"
  --speculative-config "$SPEC_JSON"
  --engram-config "$ENGRAM_JSON"
  --additional-config "$ADDITIONAL_JSON"
  # Both differ from the v0.34.0 defaults (bounded replay on, interval 0).
  --no-swa-bounded-replay
  --prefix-cache-retention-interval "$DSV41_PREFIX_CACHE_RETENTION_INTERVAL"
)

if [ "$DSV41_LB_MODE" = "external" ]; then
  ARGS+=(
    --data-parallel-size "$DSV41_DP"
    --data-parallel-size-local "$DSV41_DP"
    --data-parallel-multi-port-external-lb
    --port "$DSV41_DP_BASE_PORT"
    --data-parallel-supervisor-port "$DSV41_DP_SUPERVISOR_PORT"
  )
  if [ "$DSV41_KV_EVENTS" = "1" ]; then
    KV_JSON=$(printf '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:%s","topic":"kv-events"}' "$DSV41_KV_EVENTS_BASE_PORT")
    ARGS+=(--kv-events-config "$KV_JSON")
  fi
else
  ARGS+=(--data-parallel-size "$DSV41_DP" --port "$DSV41_PORT")
fi
[ -n "$DSV41_API_KEY" ] && ARGS+=(--api-key "$DSV41_API_KEY")
[ "$DSV41_ENABLE_EXPERT_PARALLEL" = "1" ] && ARGS+=(--enable-expert-parallel)
[ "$DSV41_ENABLE_PREFIX_CACHING" = "1" ] && ARGS+=(--enable-prefix-caching)
[ "$DSV41_ENABLE_PROMPT_TOKENS_DETAILS" = "1" ] && ARGS+=(--enable-prompt-tokens-details)
if [ -n "${DSV41_EXTRA_SERVE_ARGS// /}" ]; then
  # Deliberately simple word splitting: do not put spaces inside a value here.
  # shellcheck disable=SC2206
  EXTRA=( $DSV41_EXTRA_SERVE_ARGS )
  for arg in "${EXTRA[@]}"; do
    case "$arg" in
      --renderer-num-workers|--renderer-num-workers=*|--additional-config|--additional-config=*|--compilation-config|--compilation-config=*)
        echo "[serve] 额外参数 ${arg%%=*} 与性能配置冲突，请改用 DSV41_* 配置" >&2
        exit 1 ;;
    esac
  done
  ARGS+=("${EXTRA[@]}")
fi

if [ "${ROUTER_RESTART:-0}" != "1" ]; then
  bash "$SELF_DIR/apply_patches.sh" --deployment verify || {
    echo "[serve] 补丁校验失败，请检查补丁记录，更新序列后需重建容器" >&2
    exit 1
  }
  dsv41_kv_validate
  if [ "$DSV41_KV_OFFLOAD" = "1" ]; then
    for arg in "${ARGS[@]}"; do
      case "$arg" in
        --kv-transfer-config|--kv-transfer-config=*|--kv-offloading-size|--kv-offloading-size=*|--no-enable-prefix-caching|--swa-bounded-replay)
          dsv41_kv_error "KV offload 与额外参数 $arg 冲突"
          ;;
      esac
    done
    kv_conf=$(dsv41_kv_config_dir)
    if [ "$(cat "${kv_conf%/*}/ready" 2>/dev/null || true)" != "$kv_conf" ] ||
       ! dsv41_kv_configs_match "$kv_conf" || ! dsv41_kv_meta_ready; then
      dsv41_kv_error "Memcache 配置不匹配或 MetaService 未就绪；请以同一配置运行 container.sh up"
    fi

    export PYTHONHASHSEED=0
    export MMC_LOCAL_CONFIG_PATH="$kv_conf/mmc-local.conf"
    kv_lib=$("$PY" -c '
from importlib.util import find_spec
from pathlib import Path

spec = find_spec("memcache_hybrid")
if spec is None or not spec.submodule_search_locations:
    raise SystemExit("找不到 memcache_hybrid，请核对离线 A3 镜像")
print(Path(next(iter(spec.submodule_search_locations))) / "lib")
')
    export LD_LIBRARY_PATH="$kv_lib:$LD_LIBRARY_PATH"
    "$PY" - <<'PY'
from importlib.metadata import version

from memcache_hybrid import DistributedObjectStore

print(f"[kv] memcache-hybrid {version('memcache-hybrid')}, memfabric-hybrid {version('memfabric-hybrid')}")
PY
    KV_TRANSFER_JSON=$(printf '{"kv_connector":"AscendStoreConnector","kv_role":"kv_both","kv_load_failure_policy":"fail","kv_connector_extra_config":{"backend":"memcache","use_layerwise":false,"lookup_rpc_port":"%s"}}' "$DSV41_PORT")
    ARGS+=(--kv-transfer-config "$KV_TRANSFER_JSON")
    echo "[kv] host_shm DRAM=${DSV41_KV_DRAM_GIB_PER_WORKER}GiB/worker，metrics=127.0.0.1:$DSV41_KV_METRICS_PORT"
  fi
fi

# ---- launch ----------------------------------------------------------------
echo "[serve] runtime=$DSV41_RUNTIME ROOTFS=$DSV41_ROOTFS instance=$DSV41_INSTANCE_ID offline=$DSV41_OFFLINE"
echo "[serve] model=$DSV41_MODEL tp=$DSV41_TP dp=$DSV41_DP port=$DSV41_PORT served=$DSV41_SERVED_NAME"
echo "[serve] api-key: $([ -n "$DSV41_API_KEY" ] && echo "已启用 (len=${#DSV41_API_KEY})" || echo "未启用 (仅限内网)")"
echo "[serve] DSpark K=$DSV41_SPEC_TOKENS FULL_DECODE_ONLY max_len=$DSV41_MAX_MODEL_LEN prompt_tokens_details=$DSV41_ENABLE_PROMPT_TOKENS_DETAILS"
echo "[serve] prefix cache: retention_interval=$DSV41_PREFIX_CACHE_RETENTION_INTERVAL swa_bounded_replay=off"
echo "[serve] engram: cpu_offload=true dp_shared_memory=true"
echo "[serve] 日志：$LOG_FILE"

if [ "$DSV41_LB_MODE" = "external" ]; then
  "$PY" -c 'import aiohttp, zmq, msgspec' 2>/dev/null || {
    echo "[serve] ❌ external 模式需要 router 依赖: aiohttp pyzmq msgspec" >&2
    exit 1
  }
fi

if [ "${ROUTER_RESTART:-0}" = "1" ]; then
  if [ "$DSV41_LB_MODE" != "external" ]; then
    echo "[serve] ❌ ROUTER_RESTART=1 仅用于 DSV41_LB_MODE=external" >&2
    exit 1
  fi
  stop_router
  start_router
  exit 0
fi

DSV41_STATIC_DIR=""
if [ "$DSV41_STATIC_KERNEL" = 1 ]; then
  dsv41_static_workdir || { echo "[serve] 无法准备静态编译目录" >&2; exit 1; }
fi
echo "[v41-perf] requested $DSV41_PERF_SUMMARY fast_reload=$DSV41_STATIC_KERNEL_FAST_RELOAD buckets=$DSV41_DECODE_BUCKETS cache=${DSV41_STATIC_DIR:-off}" | tee "$LOG_FILE"

# Change cwd in the engine process only. The router, PID and log paths keep
# the caller's working directory. Exec preserves the worker PID for cleanup.
exec_engine() {
  if [ -n "$DSV41_STATIC_DIR" ]; then cd "$DSV41_STATIC_DIR" || exit 1; fi
  exec "$@" "$PY" -m vllm.entrypoints.cli.main "${ARGS[@]}"
}

filter_serve_log() {
  LC_ALL=C awk '/"GET \/(health|metrics) HTTP\/[0-9.]+" 2[0-9][0-9]([[:space:]]|$)/ {next} {print; fflush()}'
}

if [ "${1:-}" = "run" ]; then
  # Keep the real Python PID and forward signals correctly.
  exec > >(filter_serve_log | tee -a "$LOG_FILE") 2>&1
  if [ "$DSV41_LB_MODE" = "external" ]; then
    start_router
    trap 'stop_router' EXIT INT TERM
    (exec_engine)
    rc=$?
    stop_router
    exit $rc
  fi
  exec_engine
fi

exec_engine nohup >> "$LOG_FILE" 2>&1 &
cpid=$!
disown 2>/dev/null || true
echo "$cpid" > "$DSV41_SERVE_PID_FILE"
echo "[serve] 已提交 pid=${cpid}，run_id=$RUN_ID"
if [ "$DSV41_LB_MODE" = "external" ]; then
  start_router
  echo "[serve] DP supervisor health: curl --noproxy '*' http://127.0.0.1:$DSV41_DP_SUPERVISOR_PORT/health"
  echo "[serve] rank endpoints: $(seq -f "http://127.0.0.1:%g" "$DSV41_DP_BASE_PORT" $((DSV41_DP_BASE_PORT + DSV41_DP - 1)) | tr '\n' ' ')"
fi
echo "[serve] 健康检查：curl --noproxy '*' http://127.0.0.1:$DSV41_PORT/health"
echo "[serve] 停服：STOP=1 bash $SELF_DIR/serve.sh"
