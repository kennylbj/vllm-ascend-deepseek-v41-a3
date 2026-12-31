#!/usr/bin/env bash
# shellcheck shell=bash
# =============================================================================
# common.sh — shared defaults and helpers for vllm-ascend-deepseek-v41-a3
#
# Source this file from other scripts:
#     . "$(dirname "$0")/common.sh"
#
# Precedence (high → low):
#   1. exported environment variables
#   2. config/dsv41.local.env
#   3. config/dsv41.env
#   4. defaults below
# =============================================================================

if [ -n "${DSV41_COMMON_SH_LOADED:-}" ]; then
  return 0 2>/dev/null || exit 0
fi
DSV41_COMMON_SH_LOADED=1

DSV41_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export DSV41_PROJECT_ROOT

# Load configuration files. They are plain shell files with KEY=VALUE lines.
# Exported DSV41_* variables keep precedence over file values: snapshot them
# first, source the files, then restore the snapshot.
# Check before sourcing or exporting anything from these trusted shell files.
# systemd reads its optional override separately, so check it on the host too.
dsv41_private_config() {
  local file="$1" mode
  [ -e "$file" ] || [ -L "$file" ] || return 0
  if [ -f "$file" ] && [ ! -L "$file" ] && [ -O "$file" ]; then
    mode=$(stat -c %a "$file" 2>/dev/null || stat -f %Lp "$file") || return 1
    case "$mode" in 600|400) return 0 ;; esac
  fi
  echo "Require a regular config owned by the service user with mode 0600 or 0400: $file" >&2
  return 1
}
for _dsv41_cfg in "$DSV41_PROJECT_ROOT/config/dsv41.env" "$DSV41_PROJECT_ROOT/config/dsv41.local.env"; do
  dsv41_private_config "$_dsv41_cfg" || exit 1
done
if [ -n "${INVOCATION_ID:-}" ] && [ "${DSV41_IN_CONTAINER:-0}" != 1 ]; then
  dsv41_private_config /etc/dsv41.env || exit 1
fi
# Keep exported credentials in memory. Child processes inherit the resolved
# settings, including their origins, so one launch uses a consistent snapshot.
dsv41_load_config() {
  local name file
  local -a inherited=()
  while IFS= read -r name; do
    case "$name" in
      DSV41_*) inherited+=("$name=${!name}") ;;
    esac
  done < <(compgen -e)
  DSV41_GPU_MEM_UTIL_SOURCE=default
  DSV41_BOUNDED_MC2_SOURCE=default
  if [ -n "${DSV41_GPU_MEM_UTIL:-}" ]; then DSV41_GPU_MEM_UTIL_SOURCE=environment; fi
  if [ -n "${DSV41_BOUNDED_MC2:-}" ]; then DSV41_BOUNDED_MC2_SOURCE=environment; fi
  for file in "$DSV41_PROJECT_ROOT/config/dsv41.env" "$DSV41_PROJECT_ROOT/config/dsv41.local.env"; do
    [ -f "$file" ] || continue
    set -a
    # shellcheck disable=SC1090
    . "$file"
    set +a
    for name in DSV41_GPU_MEM_UTIL DSV41_BOUNDED_MC2; do
      local source_var="${name}_SOURCE"
      if [ "${!source_var}" != environment ] && grep -Eq "^[[:space:]]*(export[[:space:]]+)?$name=" "$file"; then
        printf -v "$source_var" '%s' "${file##*/}"
      fi
    done
  done
  export "${inherited[@]}"
  export DSV41_GPU_MEM_UTIL_SOURCE DSV41_BOUNDED_MC2_SOURCE
  export DSV41_CONFIG_ROOT="$DSV41_PROJECT_ROOT"
}
if [ "${DSV41_CONFIG_ROOT:-}" != "$DSV41_PROJECT_ROOT" ]; then dsv41_load_config; fi
unset _dsv41_cfg

# ---- paths -----------------------------------------------------------------
: "${DSV41_ROOTFS:=/cache/dsv41-v035rc1-rootfs}"
: "${DSV41_MODEL:=$DSV41_PROJECT_ROOT/models/DeepSeek-V4.1-Flash-1214-w4a8-Ascend}"
: "${DSV41_RESULTS:=$DSV41_PROJECT_ROOT/logs}"
: "${DSV41_LOG_DIR:=$DSV41_PROJECT_ROOT/logs}"
: "${DSV41_PID_DIR:=/tmp}"

# ---- service ---------------------------------------------------------------
: "${DSV41_PORT:=8021}"
: "${DSV41_HOST:=0.0.0.0}"
: "${DSV41_SERVED_NAME:=dsv41}"
: "${DSV41_DP:=4}"
: "${DSV41_TP:=4}"

# API key. Accept the legacy name as a fallback but prefer DSV41_API_KEY.
: "${DSV41_API_KEY=${DSV41_W8A8_API_KEY:-}}"

# ---- pid files -------------------------------------------------------------
: "${DSV41_SERVE_PID_FILE:=$DSV41_PID_DIR/dsv41_serve.pid}"
: "${DSV41_WATCHDOG_PID_FILE:=$DSV41_PID_DIR/dsv41_watchdog.pid}"
: "${DSV41_ROUTER_PID_FILE:=$DSV41_PID_DIR/dsv41_router.pid}"
: "${DSV41_DP_BASE_PORT:=$((DSV41_PORT + 1))}"
: "${DSV41_DP_SUPERVISOR_PORT:=$((DSV41_PORT - 1))}"

# ---- runtime ---------------------------------------------------------------
# native: run the extracted rootfs directly on the host (needs host glibc >= the
#         image's, i.e. 2.35 for the Ubuntu 22.04 based Ascend image).
# docker: run vLLM inside a long-lived container created from a locally loaded
#         image (scripts/container.sh). Works on older hosts such as Kylin V10
#         (glibc 2.28) and needs no registry access.
: "${DSV41_RUNTIME:=native}"
: "${DSV41_IMAGE:=quay.io/ascend/vllm-ascend:v0.35.0rc1-a3}"
readonly DSV41_RELEASE_ID=sha256:154016730f23aa39fc0e3957ce84dec51dd81160620305e0ee17df3d277b6561
: "${DSV41_CONTAINER:=dsv41-v035rc1}"
: "${DSV41_STATE_DIR:=$DSV41_PROJECT_ROOT/state/v035rc1}"
# Identifies the processes of this deployment (see "process scoping" below).
: "${DSV41_INSTANCE_ID:=dsv41-$DSV41_PORT}"

case "$DSV41_RUNTIME" in
  native|docker) ;;
  *)
    echo "[common] DSV41_RUNTIME 只能是 native 或 docker (当前: $DSV41_RUNTIME)" >&2
    return 1 2>/dev/null || exit 1
    ;;
esac

export DSV41_ROOTFS DSV41_MODEL DSV41_RESULTS DSV41_LOG_DIR DSV41_PID_DIR
export DSV41_PORT DSV41_HOST DSV41_SERVED_NAME DSV41_DP DSV41_TP
export DSV41_API_KEY DSV41_SERVE_PID_FILE DSV41_WATCHDOG_PID_FILE DSV41_ROUTER_PID_FILE
export DSV41_DP_BASE_PORT DSV41_DP_SUPERVISOR_PORT
export DSV41_RUNTIME DSV41_IMAGE DSV41_CONTAINER DSV41_STATE_DIR DSV41_INSTANCE_ID

# Shared by the host watchdog, cutover checks and the in-container router.
: "${DSV41_SWA_BOUNDED_REPLAY:=0}"
: "${DSV41_LB_MODE=internal}"
case "$DSV41_LB_MODE" in
  external|internal) ;;
  *) echo "Invalid DSV41_LB_MODE, use external or internal" >&2; exit 1 ;;
esac
# Tune the Docker production profile independently of the native fallback.
if [ "$DSV41_RUNTIME" = docker ]; then
  : "${DSV41_GPU_MEM_UTIL:=0.88}"
  if [ "$DSV41_LB_MODE" = external ]; then
    : "${DSV41_BOUNDED_MC2:=1}"
  fi
fi
: "${DSV41_BOUNDED_MC2:=0}"
: "${DSV41_GPU_MEM_UTIL:=0.92}"
: "${DSV41_MAX_MODEL_LEN:=425984}"
export DSV41_BOUNDED_MC2 DSV41_GPU_MEM_UTIL DSV41_MAX_MODEL_LEN
DSV41_DRAIN_FILE="$DSV41_PID_DIR/$DSV41_INSTANCE_ID.drain"
export DSV41_DRAIN_FILE DSV41_LB_MODE DSV41_SWA_BOUNDED_REPLAY

# ---- helpers ---------------------------------------------------------------

# Health checks and local API calls must never go through a corporate proxy.
dsv41_unset_proxy() {
  unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
  export no_proxy="127.0.0.1,localhost,::1,${no_proxy:-}"
  export NO_PROXY="$no_proxy"
}

dsv41_log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >&2
}

# True when the current shell already runs inside the project's container
# (container.sh creates it with DSV41_IN_CONTAINER=1).
dsv41_in_container() {
  [ "${DSV41_IN_CONTAINER:-0}" = "1" ]
}

# With DSV41_RUNTIME=docker, scripts that need the image's Python / sources
# call this near the top: it re-runs the script inside the container (and never
# returns). On the native runtime, or when already in the container, it is a no-op.
#   dsv41_reexec_in_container "$SELF_DIR/serve.sh" "$@"
dsv41_reexec_in_container() {
  [ "$DSV41_RUNTIME" = "docker" ] || return 0
  dsv41_in_container && return 0
  local script="$1"
  shift
  exec bash "$DSV41_PROJECT_ROOT/scripts/container.sh" exec -- bash "$script" "$@"
}

# True when a cmdline belongs to this deployment's vLLM server. External-LB
# mode runs a multi-port supervisor whose command line has no --port 8021.
dsv41_is_serve_cmd() {
  case "$1 " in
    *vllm.entrypoints.cli.main*"--port $DSV41_PORT "*) return 0 ;;
    *vllm.entrypoints.cli.main*"--data-parallel-multi-port-external-lb"*"--data-parallel-supervisor-port $DSV41_DP_SUPERVISOR_PORT "*) return 0 ;;
  esac
  return 1
}

# Return the PID of the vLLM server / DP supervisor for this deployment.
# Prefer the pid file; fall back to scanning /proc for the entrypoint command.
dsv41_find_serve_pid() {
  local pid="" p cmd
  if [ -f "$DSV41_SERVE_PID_FILE" ]; then
    pid=$(cat "$DSV41_SERVE_PID_FILE" 2>/dev/null || true)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)
      if dsv41_is_serve_cmd "$cmd"; then echo "$pid"; return 0; fi
    fi
  fi
  for p in /proc/[0-9]*; do
    pid=${p#/proc/}
    [ -r "$p/cmdline" ] || continue
    cmd=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null) || continue
    if dsv41_is_serve_cmd "$cmd"; then echo "$pid"; return 0; fi
  done
  return 1
}

dsv41_find_router_pid() {
  local pid="" p cmd
  if [ -f "$DSV41_ROUTER_PID_FILE" ]; then
    pid=$(cat "$DSV41_ROUTER_PID_FILE" 2>/dev/null || true)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)
      case "$cmd " in *prefix_router.py*"--listen $DSV41_PORT "*) echo "$pid"; return 0 ;; esac
    fi
  fi
  for p in /proc/[0-9]*; do
    pid=${p#/proc/}
    [ -r "$p/cmdline" ] || continue
    cmd=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null) || continue
    case "$cmd " in *prefix_router.py*"--listen $DSV41_PORT "*) echo "$pid"; return 0 ;; esac
  done
  return 1
}

dsv41_owned_pid() {
  [[ "$1" =~ ^[1-9][0-9]*$ ]] && [ "$1" -gt 1 ] &&
    grep -qazxF -- "DSV41_PROC_TAG=$DSV41_INSTANCE_ID" "/proc/$1/environ" 2>/dev/null
}

# ---- process scoping -------------------------------------------------------
# serve.sh exports DSV41_PROC_TAG=<DSV41_INSTANCE_ID> right before it launches
# the vLLM server and the router, so every descendant — including orphaned
# workers whose parent already died — carries the tag in /proc/<pid>/environ.
# Cleanup only touches tagged processes: other vLLM / NPU jobs sharing the node
# (other models, other containers) are never killed.
dsv41_instance_pids() {
  local p pid
  for p in /proc/[0-9]*; do
    pid=${p#/proc/}
    [ "$pid" = "$$" ] && continue
    [ -r "$p/environ" ] || continue
    if dsv41_owned_pid "$pid"; then
      echo "$pid"
    fi
  done
}

# Recheck ownership immediately before signalling, including orphaned workers.
dsv41_cleanup_residual() {
  local pid i
  for pid in $(dsv41_instance_pids); do
    dsv41_owned_pid "$pid" || continue
    dsv41_log "Cleaning residual worker pid=$pid"
    kill -KILL "$pid" 2>/dev/null || :
  done
  for i in {1..10}; do
    if [ -z "$(dsv41_instance_pids)" ]; then
      rm -f "$DSV41_SERVE_PID_FILE" "$DSV41_ROUTER_PID_FILE"
      return
    fi
    sleep 1
  done
  dsv41_log "Workers still present. Preserving the pool."
  return 1
}

dsv41_stop_router() {
  local pid i
  pid=$(dsv41_find_router_pid || true)
  if [ -n "$pid" ]; then
    dsv41_owned_pid "$pid" || { dsv41_log "Unowned router pid=$pid"; return 1; }
    kill -TERM "$pid" 2>/dev/null || :
    for i in {1..10}; do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    if dsv41_owned_pid "$pid"; then kill -KILL "$pid" 2>/dev/null || :; fi
  fi
  rm -f "$DSV41_ROUTER_PID_FILE"
}
