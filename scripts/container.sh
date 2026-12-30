#!/usr/bin/env bash
# =============================================================================
# container.sh — manage the long-lived vLLM Ascend container (DSV41_RUNTIME=docker)
#
# Why: the rootfs runtime runs the image's binaries directly on the host and
# therefore needs host glibc >= the image's (Ubuntu 22.04 → 2.35). On older hosts
# (e.g. Kylin V10, glibc 2.28) the service must run inside a container created
# from the locally loaded image — no registry access needed.
#
# The container is an idle shell host (`sleep infinity`, --init). It shares the
# host's network, IPC and PID namespaces, so:
#   * ports are plain host ports (8021 router, 8020 supervisor, 8022-8025 ranks)
#   * host-side tools (watchdog.sh, kill_vllm.sh, doctor.sh) see the container's
#     processes in /proc under the same PIDs
# Only the parts that need the image's Python / sources (serve.sh start path,
# apply_patches.sh) run inside, through `docker exec`.
#
# Usage:
#   bash scripts/container.sh up          # create/start + apply patches + Memcache by default
#   bash scripts/container.sh status
#   bash scripts/container.sh exec [--] <cmd...>   # run a command inside
#   bash scripts/container.sh shell
#   bash scripts/container.sh down         # stop vLLM container, then clean up its MetaService
#   bash scripts/container.sh recreate     # rm + up (after changing mounts/args)
#   bash scripts/container.sh print-cmd    # show the docker run command, run nothing
#   bash scripts/container.sh print-args   # same, one raw argument per line
#
# Settings (env or config/dsv41.local.env):
#   DSV41_IMAGE=quay.io/ascend/vllm-ascend:v0.35.0rc1-a3   DSV41_CONTAINER=dsv41
#   DSV41_STATE_DIR      host dir for /root/.cache (compile caches) and /root/ascend (CANN logs)
#   DSV41_DOCKER_PRIVILEGED=1   0 → explicit --device list instead of --privileged
#   DSV41_DOCKER_EXTRA_ARGS     extra `docker run` words (no spaces inside a value)
#   DSV41_DOCKER_EXTRA_MOUNTS   extra "-v" specs, space separated (host:container[:opts])
#   DSV41_HOST_ROOT      prefix for host paths under /usr/local, /etc, /dev (tests only)
# =============================================================================
set -Eeuo pipefail

SELF_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=common.sh
. "$SELF_DIR/common.sh"
# shellcheck source=kv_offload.sh
. "$SELF_DIR/kv_offload.sh"

: "${DSV41_DOCKER_BIN:=docker}"
: "${DSV41_DOCKER_PRIVILEGED:=1}"
: "${DSV41_DOCKER_EXTRA_ARGS:=}"
: "${DSV41_DOCKER_EXTRA_MOUNTS:=}"
: "${DSV41_SKIP_PATCHES:=0}"
: "${DSV41_HOST_ROOT:=}"

HR="$DSV41_HOST_ROOT"
RUN_ARGS=()
MOUNTED_SAME_PATH=" "
MISSING_REQUIRED=0

die()  { echo "[container] ❌ $*" >&2; exit 1; }
warn() { echo "[container] ⚠ $*" >&2; }
info() { echo "[container] $*"; }

need_docker() {
  command -v "$DSV41_DOCKER_BIN" >/dev/null 2>&1 || die "找不到 $DSV41_DOCKER_BIN 命令"
  "$DSV41_DOCKER_BIN" info >/dev/null 2>&1 || die "docker daemon 不可用（systemctl status docker）"
}

# ---- Memcache MetaService lifecycle -----------------------------------------

kv_meta_inspect() {
  "$DSV41_DOCKER_BIN" container inspect -f "$2" "$1"
}

# Only a successful Docker inventory can establish absence after an inspect
# error. A failed/empty inspect of a listed container must abort the operation.
container_field() {
  local name="$1" format="$2" value names
  if value=$(kv_meta_inspect "$name" "$format" 2>/dev/null) && [ -n "$value" ]; then
    printf '%s\n' "$value"
    return 0
  fi
  names=$("$DSV41_DOCKER_BIN" container ls --all --format '{{.Names}}') ||
    die "Cannot establish Docker container inventory"
  if grep -Fxq -- "$name" <<< "$names"; then
    die "Cannot inspect existing container $name"
  fi
}

container_state() {
  container_field "$DSV41_CONTAINER" '{{.State.Status}}'
}

pool_exists() {
  local meta provider
  meta=$(container_field "$DSV41_CONTAINER-mmc-meta" '{{.Id}}') || die "Unknown MetaService state"
  provider=$(container_field "$DSV41_CONTAINER-mmc-provider" '{{.Id}}') || die "Unknown provider state"
  [ -n "$meta" ] || [ -n "$provider" ]
}

kv_check_ports_free() {
  local listeners port
  if command -v ss >/dev/null 2>&1; then
    listeners=$(ss -ltn) || die "无法检查 Memcache 端口"
  elif command -v netstat >/dev/null 2>&1; then
    listeners=$(netstat -ltn) || die "无法检查 Memcache 端口"
  else
    die "检查 Memcache 端口需要 ss 或 netstat"
  fi
  for port in "$DSV41_KV_META_PORT" "$DSV41_KV_STORE_PORT" "$DSV41_KV_METRICS_PORT"; do
    if awk -v port="$port" '$4 ~ (":" port "$") { busy=1 } END { exit !busy }' <<< "$listeners"; then
      die "Memcache 端口 $port 已被占用，请更换 DSV41_KV_*_PORT"
    fi
  done
}

kv_write_file() {
  local tmp
  tmp=$(mktemp "$1.XXXXXX")
  cat > "$tmp"
  mv -f "$tmp" "$1"
}

kv_identity() {
  kv_meta_inspect "$1" '{{.Id}} {{.State.StartedAt}}'
}

kv_owned() {
  [ "$(kv_meta_inspect "$1" '{{index .Config.Labels "io.dsv41.kv.owner"}}')" = "$DSV41_PROJECT_ROOT:$DSV41_INSTANCE_ID" ]
}

kv_expected() {
  kv_owned "$1" &&
    [ "$(kv_meta_inspect "$1" '{{.Image}}')" = "$DSV41_RELEASE_ID" ] &&
    [ "$(kv_meta_inspect "$1" '{{index .Config.Labels "io.dsv41.kv.config"}}')" = "$(dsv41_kv_fingerprint)" ]
}

kv_matches() {
  kv_expected "$1" &&
    [ "$(kv_meta_inspect "$1" '{{.State.Status}}')" = running ]
}

kv_generation() {
  dsv41_kv_fingerprint
  kv_identity "$DSV41_CONTAINER-mmc-meta" || return 1
  kv_identity "$DSV41_CONTAINER-mmc-provider" || return 1
}

kv_health() {
  local ready="$DSV41_RESULTS/kv/$DSV41_CONTAINER/ready"
  dsv41_kv_validate || return 1
  [ "$DSV41_KV_OFFLOAD" = 1 ] || return 0
  kv_matches "$DSV41_CONTAINER-mmc-meta" &&
    kv_matches "$DSV41_CONTAINER-mmc-provider" &&
    cmp -s "$ready" <(kv_generation) && dsv41_kv_ready
}

kv_cleanup_attempt() {
  local id
  for id in "${NEW_PROVIDER:-}" "${NEW_META:-}"; do
    [ -n "$id" ] || continue
    if kv_owned "$id"; then "$DSV41_DOCKER_BIN" rm -f "$id" >/dev/null || true; fi
  done
  if [ -n "${NEW_MAIN:-}" ] && main_owned "$NEW_MAIN"; then
    "$DSV41_DOCKER_BIN" rm -f "$NEW_MAIN" >/dev/null || true
  fi
}

check_workers_stopped() {
  if dsv41_find_serve_pid >/dev/null || [ -n "$(dsv41_instance_pids)" ]; then
    die "Serving processes still present, preserving pool"
  fi
}

kv_meta_up() {
  local image_id="$1" meta="$DSV41_CONTAINER-mmc-meta" provider="$DSV41_CONTAINER-mmc-provider"
  local conf ready deadline
  conf=$(dsv41_kv_config_dir)
  ready="${conf%/*}/ready"
  if pool_exists; then
    if kv_health; then return 0; fi
    # Both services normally exit on host shutdown. Never reconnect live workers.
    if kv_expected "$meta" && kv_expected "$provider" &&
       [ "$(kv_meta_inspect "$meta" '{{.State.Status}}')" = exited ] &&
       [ "$(kv_meta_inspect "$provider" '{{.State.Status}}')" = exited ]; then
      check_workers_stopped
      kv_meta_down
    else
      die "Memcache 归属、镜像或配置不匹配 / provider unhealthy. Drain workers and run down first."
    fi
  fi
  check_workers_stopped
  rm -f "$ready"
  kv_check_ports_free
  "$DSV41_DOCKER_BIN" exec "$DSV41_CONTAINER" python3 "$SELF_DIR/lib/host_capacity.py" \
    "$DSV41_KV_POOL_GIB" "$DSV41_HOST_RESERVE_GIB"
  mkdir -p "$conf"
  dsv41_kv_meta_config | kv_write_file "$conf/mmc-meta.conf"
  dsv41_kv_local_config | kv_write_file "$conf/mmc-local.conf"
  dsv41_kv_local_config "$DSV41_KV_POOL_GIB" | kv_write_file "$conf/mmc-local-standalone.conf"

  local -a base=(run -d --pull=never --init --net=host --ipc=host
    --label "io.dsv41.kv.owner=$DSV41_PROJECT_ROOT:$DSV41_INSTANCE_ID"
    --label "io.dsv41.kv.config=$(dsv41_kv_fingerprint)"
    -v "$conf:/etc/dsv41-memcache:ro")
  NEW_META=""
  NEW_PROVIDER=""
  trap kv_cleanup_attempt EXIT
  NEW_META=$("$DSV41_DOCKER_BIN" "${base[@]}" --name "$meta" \
    -e MMC_META_CONFIG_PATH=/etc/dsv41-memcache/mmc-meta.conf \
    --entrypoint python3 "$image_id" -c 'from memcache_hybrid import MetaService; MetaService.main()')
  deadline=$((SECONDS + 60))
  until dsv41_kv_capacity 0; do
    if [ "$SECONDS" -ge "$deadline" ] || ! kv_matches "$NEW_META"; then
      die "MetaService 未就绪"
    fi
    sleep 1
  done

  RUN_ARGS=("${base[@]}" --name "$provider" --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576)
  device_args
  mount_host "$HR/usr/local/Ascend/driver/lib64" /usr/local/Ascend/driver/lib64 ro required
  mount_host "$HR/usr/local/Ascend/driver/version.info" /usr/local/Ascend/driver/version.info ro required
  mount_host "$HR/etc/hccn.conf" /etc/hccn.conf ro required
  [ "$MISSING_REQUIRED" = 0 ] || die "Missing provider driver or hccn.conf"
  NEW_PROVIDER=$("$DSV41_DOCKER_BIN" "${RUN_ARGS[@]}" -v "$SELF_DIR:/dsv41:ro" \
    -e MMC_LOCAL_CONFIG_PATH=/etc/dsv41-memcache/mmc-local-standalone.conf \
    --entrypoint bash "$image_id" /dsv41/image_env.sh python3 /dsv41/lib/memcache_service.py)
  deadline=$((SECONDS + 600))
  while [ "$SECONDS" -lt "$deadline" ]; do
    kv_matches "$NEW_PROVIDER" && kv_matches "$NEW_META" || break
    if "$DSV41_DOCKER_BIN" logs --tail 100 "$NEW_PROVIDER" 2>&1 | grep -Fx 'DSV41 provider initialized' >/dev/null &&
       dsv41_kv_capacity "$DSV41_KV_POOL_GIB"; then
      kv_generation | kv_write_file "$ready"
      trap - EXIT
      info "Standalone Memcache ready ($DSV41_KV_POOL_GIB GiB)"
      return 0
    fi
    sleep 2
  done
  die "Provider 未就绪 or wrong DRAM capacity"
}

kv_meta_down() {
  local name id
  local -a ids=()
  # Verify the whole group first. Do not remove a healthy provider only to
  # discover that the MetaService cannot be inspected or belongs to someone else.
  for name in "$DSV41_CONTAINER-mmc-provider" "$DSV41_CONTAINER-mmc-meta"; do
    id=$(container_field "$name" '{{.Id}}') || die "Unknown sidecar state for $name"
    if [ -n "$id" ]; then
      kv_owned "$id" || die "Cannot confirm Memcache ownership for $name"
      ids+=("$id")
    fi
  done
  if [ "${#ids[@]}" -gt 0 ]; then
    for id in "${ids[@]}"; do
      "$DSV41_DOCKER_BIN" stop -t 30 "$id" >/dev/null
      "$DSV41_DOCKER_BIN" rm "$id" >/dev/null
    done
  fi
  rm -f "$DSV41_RESULTS/kv/$DSV41_CONTAINER/ready"
}

# ---- docker run argument assembly ------------------------------------------

# Mount a host directory at the same absolute path (creating it when needed),
# unless an enclosing directory is already mounted at the same path.
mount_same_path() {
  local dir="$1" opts="${2:-}" m
  for m in $MOUNTED_SAME_PATH; do
    case "$dir/" in "$m"/*) return 0 ;; esac
  done
  mkdir -p "$dir"
  RUN_ARGS+=(-v "$dir:$dir${opts:+:$opts}")
  MOUNTED_SAME_PATH="$MOUNTED_SAME_PATH$dir "
}

# Mount a host path (usually below a Ascend install dir) when it exists.
# $4 = "required" marks mounts without which the NPU cannot work.
mount_host() {
  local src="$1" dst="$2" opts="${3:-}" kind="${4:-optional}"
  if [ ! -e "$src" ]; then
    if [ "$kind" = "required" ]; then
      MISSING_REQUIRED=1
      warn "缺少必需的挂载源: $src"
    else
      warn "跳过不存在的挂载源: $src"
    fi
    return 0
  fi
  RUN_ARGS+=(-v "$src:$dst${opts:+:$opts}")
}

device_args() {
  local d
  if [ "$DSV41_DOCKER_PRIVILEGED" = "1" ]; then
    RUN_ARGS+=(--privileged)
  else
    for d in "$HR"/dev/davinci[0-9]* "$HR/dev/davinci_manager" "$HR/dev/devmm_svm" "$HR/dev/hisi_hdc"; do
      [ -e "$d" ] && RUN_ARGS+=(--device "$d")
    done
    RUN_ARGS+=(--security-opt seccomp=unconfined --security-opt label=disable
               --cap-add SYS_NICE --cap-add IPC_LOCK)
  fi

}

mount_identity() {
  printf '%s\n' "$DSV41_PROJECT_ROOT" "$DSV41_MODEL" "$DSV41_PID_DIR" "$DSV41_LOG_DIR" \
    "$DSV41_RESULTS" "$DSV41_STATE_DIR" "$DSV41_DOCKER_PRIVILEGED" "$DSV41_DOCKER_EXTRA_ARGS" \
    "$DSV41_DOCKER_EXTRA_MOUNTS" | sha256sum | cut -d' ' -f1
}

main_owned() {
  [ "$("$DSV41_DOCKER_BIN" inspect -f '{{index .Config.Labels "io.dsv41.owner"}}' "$1")" = \
    "$DSV41_PROJECT_ROOT:$DSV41_INSTANCE_ID" ]
}

check_main_owner() {
  main_owned "$DSV41_CONTAINER" || die "Unowned container. Use the previous deployment to remove it first."
}

check_main() {
  check_main_owner
  [ "$("$DSV41_DOCKER_BIN" inspect -f '{{.Image}}' "$DSV41_CONTAINER")" = "$DSV41_RELEASE_ID" ] &&
    [ "$("$DSV41_DOCKER_BIN" inspect -f '{{index .Config.Labels "io.dsv41.mounts"}}' "$DSV41_CONTAINER")" = \
      "$(mount_identity)" ] || die "Wrong image or stale mounts, drain and recreate"
}

build_run_args() {
  local m
  RUN_ARGS=(run -d --pull=never --name "$DSV41_CONTAINER" --init --restart unless-stopped
            --label "io.dsv41.owner=$DSV41_PROJECT_ROOT:$DSV41_INSTANCE_ID"
            --label "io.dsv41.mounts=$(mount_identity)")
  device_args
  RUN_ARGS+=(--net=host --ipc=host --pid=host
             --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576
             -w "$DSV41_PROJECT_ROOT"
             -e DSV41_IN_CONTAINER=1 -e DSV41_ROOTFS=/)

  # Same-path mounts: pid files, logs and the model resolve identically on the
  # host and in the container (the compile cache key depends on the model path).
  mount_same_path "$DSV41_PROJECT_ROOT"
  case "$DSV41_PID_DIR" in
    /|/tmp) die "docker 运行时 DSV41_PID_DIR 不能是 '$DSV41_PID_DIR'（会把宿主 $DSV41_PID_DIR 整个挂进容器）；请设置专用目录，如 /run/dsv41" ;;
  esac
  mount_same_path "$DSV41_PID_DIR"
  mount_same_path "$DSV41_RESULTS"
  mount_same_path "$DSV41_LOG_DIR"
  if [ -d "$DSV41_MODEL" ]; then
    RUN_ARGS+=(-v "$DSV41_MODEL:$DSV41_MODEL:ro")
  else
    warn "模型目录不存在: $DSV41_MODEL"
  fi

  mkdir -p "$DSV41_STATE_DIR/cache" "$DSV41_STATE_DIR/ascend"
  RUN_ARGS+=(-v "$DSV41_STATE_DIR/cache:/root/.cache" -v "$DSV41_STATE_DIR/ascend:/root/ascend")

  # Host Ascend driver user-space, as in the official vllm-ascend docker recipe.
  mount_host "$HR/usr/local/Ascend/driver/lib64" /usr/local/Ascend/driver/lib64 "" required
  mount_host "$HR/usr/local/Ascend/driver/version.info" /usr/local/Ascend/driver/version.info
  mount_host "$HR/usr/local/Ascend/driver/tools/hccn_tool" /usr/local/Ascend/driver/tools/hccn_tool
  mount_host "$HR/usr/local/dcmi" /usr/local/dcmi
  mount_host "$HR/usr/local/bin/npu-smi" /usr/local/bin/npu-smi "" required
  mount_host "$HR/etc/ascend_install.info" /etc/ascend_install.info
  mount_host "$HR/etc/hccn.conf" /etc/hccn.conf
  mount_host "$HR/etc/localtime" /etc/localtime ro

  if [ -n "${DSV41_DOCKER_EXTRA_MOUNTS// /}" ]; then
    for m in $DSV41_DOCKER_EXTRA_MOUNTS; do RUN_ARGS+=(-v "$m"); done
  fi
  if [ -n "${DSV41_DOCKER_EXTRA_ARGS// /}" ]; then
    # shellcheck disable=SC2206
    local -a extra=( $DSV41_DOCKER_EXTRA_ARGS )
    RUN_ARGS+=("${extra[@]}")
  fi

  # Keep the container idle. Each exec sources the vendor environment separately.
  RUN_ARGS+=(--entrypoint sleep "$DSV41_IMAGE" infinity)
}

# ---- sub-commands -----------------------------------------------------------

cmd_print_cmd() {
  local a
  build_run_args
  printf '%s' "$DSV41_DOCKER_BIN"
  for a in "${RUN_ARGS[@]}"; do printf ' \\\n  %q' "$a"; done
  printf '\n'
}

cmd_print_args() {
  local a
  build_run_args
  for a in "${RUN_ARGS[@]}"; do printf '%s\n' "$a"; done
}

cmd_exec() {
  [ "${1:-}" = "--" ] && shift
  [ $# -gt 0 ] || die "用法: container.sh exec [--] <命令...>"
  need_docker
  [ "$(container_state)" = "running" ] || die "容器 $DSV41_CONTAINER 未运行；先执行: bash scripts/container.sh up"

  local -a args=(exec)
  local name
  # -it only for an interactive terminal, so Ctrl-C reaches `serve.sh run`
  # and background callers (watchdog, systemd) never block on stdin.
  if [ -t 0 ] && [ -t 1 ]; then args+=(-it); fi
  args+=(-w "$DSV41_PROJECT_ROOT")
  # Forward caller-side settings by name only (values stay out of `ps`). The
  # container has its own ROOTFS, PROC_TAG and Ascend environment.
  for name in $(compgen -e); do
    case "$name" in
      DSV41_ROOTFS|DSV41_IN_CONTAINER|DSV41_PROC_TAG|DSV41_HOST_ROOT) ;;
      DSV41_*|VLLM_*|HCCL_*|ROUTER_RESTART) args+=(-e "$name") ;;
    esac
  done

  check_main
  exec "$DSV41_DOCKER_BIN" "${args[@]}" "$DSV41_CONTAINER" bash "$SELF_DIR/image_env.sh" "$@"
}

cmd_shell() {
  cmd_exec -- bash
}

validate_release() {
  dsv41_kv_validate
  need_docker
  "$DSV41_DOCKER_BIN" image inspect "$DSV41_IMAGE" >/dev/null 2>&1 \
    || die "本机没有镜像 ${DSV41_IMAGE}（离线环境请先 docker load -i <镜像.tar>）"
  [ -f "$DSV41_MODEL/config.json" ] || die "找不到模型: $DSV41_MODEL/config.json"

  local want
  want=$("$DSV41_DOCKER_BIN" image inspect -f '{{.Os}}/{{.Architecture}} {{.Id}}' "$DSV41_IMAGE")
  [ "$want" = "linux/arm64 $DSV41_RELEASE_ID" ] || die "Require pinned v0.35.0rc1-a3 linux/arm64 image"
  [ "$DSV41_SKIP_PATCHES" = 0 ] || die "Patch bypass is unsupported"
  [[ "$DSV41_STATE_DIR" = /* && "$DSV41_STATE_DIR" != / ]] || die "Use a dedicated absolute state path"
}

cmd_up() {
  local state
  NEW_MAIN="" NEW_PROVIDER="" NEW_META=""
  validate_release
  state=$(container_state)
  if [ -n "$state" ]; then check_main; fi
  case "$state" in
    running)
      info "容器 $DSV41_CONTAINER 已在运行"
      ;;
    "")
      DSV41_IMAGE="$DSV41_RELEASE_ID"
      build_run_args
      [ "$MISSING_REQUIRED" = "0" ] || die "缺少必需的 Ascend 驱动挂载源（见上方告警），无法创建容器"
      info "创建容器 $DSV41_CONTAINER (镜像 $DSV41_IMAGE)"
      NEW_MAIN=$("$DSV41_DOCKER_BIN" "${RUN_ARGS[@]}")
      trap kv_cleanup_attempt EXIT
      ;;
    *)
      info "启动已存在的容器 $DSV41_CONTAINER (状态: $state)"
      "$DSV41_DOCKER_BIN" start "$DSV41_CONTAINER" >/dev/null
      ;;
  esac

  local i
  for i in $(seq 1 20); do
    "$DSV41_DOCKER_BIN" exec "$DSV41_CONTAINER" true >/dev/null 2>&1 && break
    sleep 1
  done
  "$DSV41_DOCKER_BIN" exec "$DSV41_CONTAINER" true >/dev/null 2>&1 || die "容器启动后不可 exec"

  check_main
  "$DSV41_DOCKER_BIN" exec -w "$DSV41_PROJECT_ROOT" "$DSV41_CONTAINER" \
    bash "$SELF_DIR/image_env.sh" python3 "$SELF_DIR/patch_install.py" --rootfs / apply
  if [ "$DSV41_KV_OFFLOAD" = 1 ]; then
    kv_meta_up "$DSV41_RELEASE_ID"
  elif pool_exists; then
    die "Drain and run container-down before disabling an existing KV pool"
  fi
  trap - EXIT
  info "✅ 容器就绪: $DSV41_CONTAINER"
}

stop_main_and_pool() {
  local action="$1" state id
  state=$(container_state) || die "Unknown serving container state"
  if [ -n "$state" ]; then
    id=$(kv_meta_inspect "$DSV41_CONTAINER" '{{.Id}}') || die "Cannot identify serving container"
    [ -n "$id" ] && main_owned "$id" || die "Unowned serving container"
    info "Stopping $DSV41_CONTAINER before pool teardown"
    "$DSV41_DOCKER_BIN" stop -t 30 "$id" >/dev/null
    if [ "$action" = recreate ]; then
      "$DSV41_DOCKER_BIN" rm "$id" >/dev/null
    fi
  fi
  state=$(container_state) || die "Cannot confirm serving container shutdown"
  case "$state" in
    ""|exited|created) ;;
    *) die "Serving container still active, preserving pool" ;;
  esac
  check_workers_stopped
  kv_meta_down
}

cmd_down() {
  need_docker
  stop_main_and_pool down
}

cmd_recreate() {
  validate_release
  stop_main_and_pool recreate
  cmd_up
}

cmd_status() {
  need_docker
  local state
  state=$(container_state)
  if [ -z "$state" ]; then
    echo "container: 不存在 ($DSV41_CONTAINER)"
    return 0
  fi
  if [ "$DSV41_KV_OFFLOAD" = 1 ]; then
    kv_health && echo "Standalone pool ready" || echo "Standalone pool unavailable"
  fi
  echo "container: $state ($DSV41_CONTAINER)"
  echo "image    : $("$DSV41_DOCKER_BIN" inspect -f '{{.Config.Image}}' "$DSV41_CONTAINER" 2>/dev/null)"
  echo "started  : $("$DSV41_DOCKER_BIN" inspect -f '{{.State.StartedAt}}' "$DSV41_CONTAINER" 2>/dev/null)"
}

case "${1:-status}" in
  up|down|recreate)
    mkdir -p "$DSV41_RESULTS/kv"
    exec 9>"$DSV41_RESULTS/kv/$DSV41_CONTAINER.lock"
    flock -n 9 || die "Another container operation is active"
    ;;
esac

case "${1:-status}" in
  pool-health) kv_health ;;
  up)         cmd_up ;;
  down)       cmd_down ;;
  recreate)   cmd_recreate ;;
  status)     cmd_status ;;
  exec)       shift; cmd_exec "$@" ;;
  shell)      cmd_shell ;;
  print-cmd)  cmd_print_cmd ;;
  print-args) cmd_print_args ;;
  -h|--help)  sed -n '2,39p' "$0" ;;
  *) echo "用法: $0 {up|down|recreate|status|exec|shell|print-cmd|print-args}" >&2; exit 1 ;;
esac
