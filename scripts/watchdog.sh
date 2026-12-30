#!/usr/bin/env bash
# =============================================================================
# watchdog.sh — health monitor and auto-restart for scripts/serve.sh
#
# Behaviour:
#   * Poll GET /health every CHECK_INTERVAL seconds (200 = healthy).
#   * Process alive but /health failing → wait GRACE_PERIOD seconds, then
#     restart (covers model loading and transient stalls).
#   * Process gone → restart immediately.
#   * Server dies during startup (missing model/rootfs, port conflict) →
#     fail fast instead of waiting the full STARTUP_TIMEOUT.
#   * Ordinary restart failure → cool down before retrying.
#   * Pool recovery → two attempts per outage, then exit with ingress closed.
#
# Usage:
#   bash scripts/watchdog.sh start     # background watchdog
#   bash scripts/watchdog.sh stop      # stop watchdog only (server keeps running)
#   bash scripts/watchdog.sh stop --all  # manual Docker: drain and stop the whole group
#   bash scripts/watchdog.sh status
#   bash scripts/watchdog.sh drain-stop | resume  # after stopping the owner
#   bash scripts/watchdog.sh run       # foreground (debug)
# =============================================================================
set -uo pipefail

SELF_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=common.sh
. "$SELF_DIR/common.sh"
. "$SELF_DIR/kv_offload.sh"

pool_healthy() {
  [ "$DSV41_KV_OFFLOAD" = 0 ] || bash "$SELF_DIR/container.sh" pool-health
}

dsv41_unset_proxy

# ---- tunables --------------------------------------------------------------
: "${DSV41_CHECK_INTERVAL:=30}"
: "${DSV41_HEALTH_TIMEOUT:=10}"
: "${DSV41_GRACE_PERIOD:=180}"
: "${DSV41_STARTUP_TIMEOUT:=3600}"
: "${DSV41_STARTUP_POLL:=15}"
: "${DSV41_STARTUP_FAIL_FAST:=120}"
: "${DSV41_FAILURE_COOLDOWN:=120}"
: "${DSV41_DRAIN_TIMEOUT:=120}"
: "${DSV41_RECOVERY_STABLE_SECONDS:=600}"
: "${DSV41_MAX_LOG_SIZE:=10485760}"
: "${DSV41_MAX_LOG_KEEP:=5}"

SELF=$(readlink -f "$0")
SERVE_SCRIPT="${DSV41_SERVE_SCRIPT:-$SELF_DIR/serve.sh}"
LOG_DIR="$DSV41_LOG_DIR"
LOG_FILE="${DSV41_WATCHDOG_LOG:-$LOG_DIR/watchdog.log}"
HEALTH_URL="http://127.0.0.1:${DSV41_PORT}/health"

mkdir -p "$LOG_DIR" "$DSV41_RESULTS" "$DSV41_PID_DIR"

# ---- logging ---------------------------------------------------------------
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >&2; }

rotate_log() {
  [ -f "$LOG_FILE" ] || return 0
  local size
  size=$(stat -c %s "$LOG_FILE" 2>/dev/null || echo 0)
  [ "$size" -lt "$DSV41_MAX_LOG_SIZE" ] && return 0
  local i
  for i in $(seq $((DSV41_MAX_LOG_KEEP - 1)) -1 1); do
    [ -f "${LOG_FILE}.$i" ] && mv -f "${LOG_FILE}.$i" "${LOG_FILE}.$((i + 1))"
  done
  mv -f "$LOG_FILE" "${LOG_FILE}.1"
}

probe_ok() {
  local status
  status=$(curl -s --noproxy '*' --max-time "${2:-3}" -o /dev/null -w '%{http_code}' "$1") &&
    [ "$status" = 200 ]
}

supervisor_ready() {
  [ "$DSV41_LB_MODE" != external ] ||
    probe_ok "http://127.0.0.1:$DSV41_DP_SUPERVISOR_PORT/health"
}

is_healthy() {
  pool_healthy && supervisor_ready && probe_ok "$HEALTH_URL" "$DSV41_HEALTH_TIMEOUT"
}

# ---- watchdog process discovery -------------------------------------------
# Works even when the pid file was lost (manual start, tmp cleanup, reboot).
watchdog_matches() {
  local pid="$1" exe script action
  [[ "$pid" =~ ^[1-9][0-9]*$ ]] && [ "$pid" != "$$" ] && [ -r "/proc/$pid/cmdline" ] || return 1
  {
    IFS= read -r -d '' exe || return 1
    # Under binfmt emulation /proc prefixes argv with QEMU and the guest binary.
    if [[ "${exe##*/}" = qemu-aarch64* ]]; then
      IFS= read -r -d '' exe && [ "${exe##*/}" = bash ] && IFS= read -r -d '' exe || return 1
    fi
    IFS= read -r -d '' script && IFS= read -r -d '' action
  } < "/proc/$pid/cmdline" 2>/dev/null || return 1
  [[ "${exe##*/}" = bash && "$action" = run ]] || return 1
  [[ "$script" = /* ]] || script="/proc/$pid/cwd/$script"
  [ "$(readlink -f "$script")" = "$SELF" ]
}

find_watchdog_pid() {
  local pid="" p
  if [ -f "$DSV41_WATCHDOG_PID_FILE" ]; then
    pid=$(cat "$DSV41_WATCHDOG_PID_FILE" 2>/dev/null || true)
    if watchdog_matches "$pid"; then echo "$pid"; return 0; fi
  fi
  for p in /proc/[0-9]*; do
    pid=${p#/proc/}
    if watchdog_matches "$pid"; then echo "$pid"; return 0; fi
  done
  return 1
}

# Two releases share the public ports. Never adopt or clean up the other
# release's supervisor or router just because it occupies the desired port.
check_endpoint_owners() {
  [ "$DSV41_RUNTIME" = docker ] || return 0
  local pid
  for pid in "$(dsv41_find_serve_pid || true)" "$(dsv41_find_router_pid || true)"; do
    [ -n "$pid" ] || continue
    if ! grep -qazxF -- "DSV41_PROC_TAG=$DSV41_INSTANCE_ID" "/proc/$pid/environ" 2>/dev/null; then
      log "Cannot verify ownership of pid=$pid for $DSV41_INSTANCE_ID. Check the previous deployment."
      return 1
    fi
  done
}

# ---- start / stop ----------------------------------------------------------
start_service() {
  check_endpoint_owners || return 1
  if is_healthy; then
    log "服务已健康 ($HEALTH_URL), 跳过启动"
    return 0
  fi
  dsv41_cleanup_residual
  # Container runtime: make sure the container is up (idempotent; also
  # re-applies patches) before serve.sh hands over to it.
  if [ "$DSV41_RUNTIME" = "docker" ]; then
    if ! bash "$SELF_DIR/container.sh" up >> "$LOG_FILE" 2>&1; then
      log "容器未就绪 (container.sh up 失败)，见 $LOG_FILE"
      return 1
    fi
  fi
  if [ "$DSV41_RUNTIME" = docker ] && [ "$DSV41_LB_MODE" = external ]; then
    touch "$DSV41_DRAIN_FILE" || return 1
  fi
  log "启动服务: bash $SERVE_SCRIPT (端口 $DSV41_PORT)"
  if [ "$DSV41_BOUNDED_MC2" = 1 ]; then
    # The launcher itself backgrounds both processes. Wait for its checks and
    # submission so a failed launch cannot be mistaken for a slow startup.
    bash "$SERVE_SCRIPT" 8>&- >> "$LOG_FILE" 2>&1 || return 1
  else
    nohup bash "$SERVE_SCRIPT" 8>&- >> "$LOG_FILE" 2>&1 &
  fi

  local waited=0 pid no_process_since=0
  while [ "$waited" -lt "$DSV41_STARTUP_TIMEOUT" ]; do
    if [ "$DSV41_RUNTIME" = docker ] && [ "$DSV41_LB_MODE" = external ] &&
       [ -e "$DSV41_DRAIN_FILE" ] && ranks_ready; then
      resume_service || return 1
    fi
    if is_healthy; then
      pid=$(dsv41_find_serve_pid || true)
      log "服务已就绪 (pid=${pid:-unknown}, 等待 ${waited}s)"
      return 0
    fi
    sleep "$DSV41_STARTUP_POLL"
    waited=$((waited + DSV41_STARTUP_POLL))
    rotate_log

    # Detect a deterministic startup failure quickly: the serve process for
    # this port exited. Do not look at global VLLM:: processes here: another
    # instance on the node would mask the failure.
    pid=$(dsv41_find_serve_pid || true)
    if [ -z "$pid" ]; then
      if [ "$no_process_since" -eq 0 ]; then
        no_process_since=$waited
      elif [ $((waited - no_process_since)) -ge "$DSV41_STARTUP_FAIL_FAST" ]; then
        log "启动失败：等待 ${waited}s 后仍无 vLLM 进程，请查看日志 $LOG_FILE"
        return 1
      fi
    else
      no_process_since=0
    fi

    if [ $((waited % 300)) -eq 0 ]; then
      log "等待服务就绪... ${waited}s / ${DSV41_STARTUP_TIMEOUT}s"
    fi
  done
  log "启动超时 (${DSV41_STARTUP_TIMEOUT}s), /health 仍不可用"
  return 1
}

stop_router() {
  local pid
  pid=$(dsv41_find_router_pid || true)
  if [ -n "$pid" ]; then
    log "停止 router pid=$pid"
    kill "$pid" 2>/dev/null || true
    local i
    for i in $(seq 1 10); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -9 "$pid" 2>/dev/null || true
  fi
  rm -f "$DSV41_ROUTER_PID_FILE"
}

ranks_ready() {
  local port
  supervisor_ready || return 1
  for ((port=DSV41_DP_BASE_PORT; port<DSV41_DP_BASE_PORT+DSV41_DP; port++)); do
    probe_ok "http://127.0.0.1:$port/health" || return 1
  done
  probe_ok "http://127.0.0.1:$DSV41_PORT/router/ready"
}

resume_service() {
  [ "$DSV41_RUNTIME" = docker ] && [ "$DSV41_LB_MODE" = external ] &&
    [ -e "$DSV41_DRAIN_FILE" ] || return 1
  ranks_ready && pool_healthy && bash "$SELF_DIR/run_check.sh" runtime-check &&
    ranks_ready && probe_ok "http://127.0.0.1:$DSV41_PORT/router/drained" &&
    pool_healthy || return 1
  rm -f "$DSV41_DRAIN_FILE" || return 1
  if ! is_healthy; then
    touch "$DSV41_DRAIN_FILE" || stop_router
    return 1
  fi
}

invalidate_pool() {
  # Publish the independent /run barrier before touching the results mount.
  # On either write failure close the router even if the other marker worked.
  local failed=0
  if [ "$DSV41_LB_MODE" = external ]; then
    touch "$DSV41_DRAIN_FILE" || failed=1
  fi
  rm -f "$DSV41_RESULTS/kv/$DSV41_CONTAINER/ready" || failed=1
  if [ "$failed" = 1 ]; then
    log "Pool invalidation failed, closing ingress and stopping recovery"
    if [ "$DSV41_LB_MODE" = external ]; then stop_router; else stop_service; fi
    return 1
  fi
}

drain_router() {
  [ "$DSV41_LB_MODE" = external ] || return 0
  if ! touch "$DSV41_DRAIN_FILE"; then
    log "Cannot publish drain marker, closing router immediately"
    stop_router
    return 1
  fi
  dsv41_find_router_pid >/dev/null || return 0
  local deadline=$((SECONDS + DSV41_DRAIN_TIMEOUT))
  while (( SECONDS < deadline )); do
    probe_ok "http://127.0.0.1:$DSV41_PORT/router/drained" 2 && return 0
    sleep 1
  done
  log "Router drain deadline reached, stopping remaining requests"
}

stop_service() {
  local pid
  check_endpoint_owners || return 1
  if [ "$DSV41_RUNTIME" = docker ]; then
    drain_router || return 1
    stop_router
  fi
  pid=$(dsv41_find_serve_pid || true)
  if [ -n "$pid" ]; then
    log "停止服务 pid=$pid"
    kill "$pid" 2>/dev/null || true
    local i
    for i in $(seq 1 30); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 2
    done
  fi
  if [ "$DSV41_RUNTIME" != docker ]; then stop_router; fi
  dsv41_cleanup_residual
}

restart_service() {
  stop_service || return 1
  start_service
}

# ---- main loop -------------------------------------------------------------
run_loop() {
  log "watchdog 启动 (port=$DSV41_PORT, health=$HEALTH_URL, interval=${DSV41_CHECK_INTERVAL}s, grace=${DSV41_GRACE_PERIOD}s)"
  local unhealthy_since=0 ever_healthy=0 pool_attempts=0 recovering=0 healthy_since=-1
  local pointer="$DSV41_PID_DIR/$DSV41_INSTANCE_ID.run" receipt="$DSV41_PID_DIR/$DSV41_INSTANCE_ID.resume"
  if [ -f "$receipt" ]; then
    # Only deploy.py writes this short-lived receipt after a successful resume.
    local now stamp expected
    now=$(date +%s)
    stamp=$(stat -c %Y "$receipt" 2>/dev/null || stat -f %m "$receipt") || return 1
    expected=$(bash "$SERVE_SCRIPT" fingerprint) || return 1
    if (( now >= stamp && now - stamp <= 120 )) && cmp -s "$pointer" "$receipt" &&
       [ "$(awk '{print $2}' "$pointer")" = "$expected" ] && ranks_ready && is_healthy; then
      ever_healthy=1
      rm -f "$receipt" || return 1
      log "Attached to verified deployment"
    else
      log "Invalid deployment receipt, refusing attachment"
      return 1
    fi
  fi
  # A cold launch has no pool yet. Start once with the router drained, and
  # leave failures for operator rollback instead of entering pool recovery.
  if [ "$DSV41_BOUNDED_MC2" = 1 ] && [ "$ever_healthy" = 0 ] &&
     ! dsv41_find_serve_pid >/dev/null; then
    touch "$DSV41_DRAIN_FILE" || return 1
    if ! start_service; then
      log "Initial startup failed. Keep ingress closed and check the logs before rollback."
      return 1
    fi
    ever_healthy=1
  fi
  while true; do
    rotate_log
    if [ "$recovering" = 1 ] || { ! pool_healthy && ! (sleep 3 && pool_healthy); }; then
      log "Standalone Memcache unavailable. Draining before pool recovery."
      healthy_since=-1
      recovering=1
      invalidate_pool || return 1
      stop_service || return 1
      bash "$SELF_DIR/container.sh" down || return 1
      if [ "$pool_attempts" -ge 2 ]; then
        log "Pool recovery exhausted. Keep ingress closed and roll back."
        return 1
      fi
      pool_attempts=$((pool_attempts + 1))
      if start_service; then
        log "Standalone pool and workers recovered"
        recovering=0
        unhealthy_since=0
      else
        sleep "$DSV41_FAILURE_COOLDOWN"
      fi
      continue
    fi
    if is_healthy; then
      # A new supervisor may be attaching to workers started with old settings.
      if [ "$ever_healthy" = 0 ] && [ "$DSV41_RUNTIME" = docker ] &&
         ! bash "$SELF_DIR/run_check.sh" runtime-check; then
        log "Existing engine failed the launch check, keeping traffic closed"
        if [ "$DSV41_LB_MODE" = external ]; then drain_router; else stop_service; fi
        return 1
      fi
      if (( healthy_since < 0 )); then healthy_since=$SECONDS; fi
      if (( SECONDS - healthy_since >= DSV41_RECOVERY_STABLE_SECONDS )); then
        pool_attempts=0
      fi
      [ "$unhealthy_since" -ne 0 ] && log "服务恢复健康"
      unhealthy_since=0
      ever_healthy=1
      sleep "$DSV41_CHECK_INTERVAL"
      continue
    fi

    healthy_since=-1
    local pid
    pid=$(dsv41_find_serve_pid || true)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      local age limit
      age=$(ps -o etimes= -p "$pid" 2>/dev/null | tr -d ' ')
      limit=$DSV41_GRACE_PERIOD
      # A watchdog attached to an already-loading server must not kill it
      # before the normal cold-start window has elapsed.
      if [ "$ever_healthy" -eq 0 ] && [ -n "$age" ] && [ "$age" -lt "$DSV41_STARTUP_TIMEOUT" ]; then
        limit=$DSV41_STARTUP_TIMEOUT
      fi
      if [ "$unhealthy_since" -eq 0 ]; then
        unhealthy_since=$(date +%s)
        log "服务进程在 (pid=$pid, age=${age:-?}s) 但 /health 异常, 进入 ${limit}s 宽限"
      fi
      local elapsed=$(( $(date +%s) - unhealthy_since ))
      if [ "$elapsed" -lt "$limit" ]; then
        sleep "$DSV41_CHECK_INTERVAL"
        continue
      fi
      log "宽限期已过 (${elapsed}s), 重启服务"
    else
      log "服务进程不存在, 重启服务"
    fi

    unhealthy_since=0
    if restart_service; then
      log "重启成功"
    else
      log "重启失败, 冷却 ${DSV41_FAILURE_COOLDOWN}s 后重试"
      sleep "$DSV41_FAILURE_COOLDOWN"
    fi
  done
}

# ---- commands --------------------------------------------------------------
cmd_start() {
  local existing
  existing=$(find_watchdog_pid || true)
  if [ -n "$existing" ]; then
    echo "$existing" > "$DSV41_WATCHDOG_PID_FILE"
    echo "watchdog 已在运行 (pid=$existing)"
    return 0
  fi
  if [ "$DSV41_BOUNDED_MC2" = 1 ]; then
    if [ -z "$DSV41_API_KEY" ] || [ "$DSV41_API_KEY" = change-me-to-a-long-random-string ]; then
      log "Set DSV41_API_KEY before starting the production watchdog"
      return 1
    fi
    bash "$SERVE_SCRIPT" print-args >/dev/null || return 1
    check_endpoint_owners || return 1
    if [ ! -s "$DSV41_RESULTS/x0ken0-1214.pin" ]; then
      log "Missing checkpoint pin. Run make checkpoint in this deployment first."
      return 1
    fi
  fi
  rm -f "$DSV41_WATCHDOG_PID_FILE"
  nohup bash "$SELF" run >> "$LOG_FILE" 2>&1 &
  echo $! > "$DSV41_WATCHDOG_PID_FILE"
  echo "watchdog 已启动 (pid=$!, log=$LOG_FILE)"
}

cmd_stop() {
  local pid
  pid=$(find_watchdog_pid || true)
  if [ -n "$pid" ]; then
    kill "$pid" 2>/dev/null || true
    local i
    for i in $(seq 1 10); do
      watchdog_matches "$pid" || break
      sleep 1
    done
    if watchdog_matches "$pid"; then kill -9 "$pid" 2>/dev/null || return 1; fi
    echo "watchdog 已停止 (pid=$pid，不影响 vLLM 服务)"
  else
    echo "watchdog 未运行"
  fi
  rm -f "$DSV41_WATCHDOG_PID_FILE"
}

cmd_stop_all() {
  if [ "$DSV41_RUNTIME" != docker ] || [ "${DSV41_CLEAN_ALL_VLLM:-0}" != 0 ]; then
    log "stop --all requires scoped Docker cleanup"
    return 1
  fi
  if systemctl is-active --quiet dsv41-container.service 2>/dev/null; then
    log "Stop dsv41-container.service first"
    return 1
  fi
  if [[ ! "$DSV41_DRAIN_TIMEOUT" =~ ^[1-9][0-9]{0,5}$ ]]; then
    log "Invalid drain timeout"
    return 1
  fi
  check_endpoint_owners && cmd_stop || return 1
  exec 8>"$DSV41_WATCHDOG_PID_FILE.lock" || return 1
  flock -w 60 8 || { log "Watchdog lock still held"; return 1; }
  stop_service && bash "$SELF_DIR/container.sh" down
}

cmd_status() {
  local wd_pid="" serve_pid="" router_pid="" health="不可达"
  wd_pid=$(find_watchdog_pid || true)
  serve_pid=$(dsv41_find_serve_pid || true)
  router_pid=$(dsv41_find_router_pid || true)
  is_healthy && health="HTTP 200"
  if [ -n "$wd_pid" ]; then echo "watchdog : 运行中 pid=$wd_pid"; else echo "watchdog : 未运行"; fi
  if [ -n "$serve_pid" ]; then echo "vllm     : 运行中 pid=$serve_pid"; else echo "vllm     : 未运行"; fi
  if [ -n "$router_pid" ]; then echo "router   : 运行中 pid=$router_pid"; else echo "router   : 未运行"; fi
  echo "health   : $health ($HEALTH_URL)"
  if [ -n "$serve_pid" ]; then
    echo "uptime   : $(ps -o etime= -p "$serve_pid" 2>/dev/null | tr -d ' ')"
  fi
}

cmd_restart() {
  if [ "$DSV41_RUNTIME" = docker ]; then
    log "Docker restart requires stopping the owner, make drain-stop and a verified relaunch. See docs/offline-deployment.md."
    return 1
  fi
  cmd_stop
  sleep 1
  cmd_start
  echo "等待服务健康..."
  local i
  for i in $(seq 1 120); do
    is_healthy && { echo "服务已就绪"; return 0; }
    sleep 5
  done
  echo "⚠ 服务尚未就绪，watchdog 会自动继续等待/重启（查看 $LOG_FILE）"
}

# Sourcing supports isolated failure-path tests without spawning real services.
if [ "${BASH_SOURCE[0]}" != "$0" ]; then return 0; fi
if [ "${STOP:-0}" = 1 ] || [ "${STATUS:-0}" = 1 ] || [ "${ROUTER_RESTART:-0}" = 1 ]; then
  log "Unset STOP, STATUS and ROUTER_RESTART before invoking the watchdog"
  exit 1
fi
case "${1:-status}" in
  start)   dsv41_require_profile && cmd_start ;;
  stop)
    if [ "$#" = 1 ]; then cmd_stop
    elif [ "$#" = 2 ] && [ "$2" = --all ]; then cmd_stop_all
    else echo "Usage: watchdog.sh stop [--all]" >&2; exit 2; fi ;;
  status)  cmd_status ;;
  restart) cmd_restart ;;
  run|drain-stop|resume)
    if [[ ! "$DSV41_DRAIN_TIMEOUT" =~ ^[1-9][0-9]{0,5}$ ||
          ! "$DSV41_RECOVERY_STABLE_SECONDS" =~ ^[1-9][0-9]{0,5}$ ]]; then
      log "Drain and recovery intervals must be positive seconds (up to six digits)"
      exit 1
    fi
    exec 8>"$DSV41_WATCHDOG_PID_FILE.lock" || exit 1
    flock -n 8 || { log "Watchdog already running"; exit 1; }
    if [ "$1" = drain-stop ]; then stop_service; exit $?; fi
    dsv41_require_profile || exit 1
    if [ "$1" = resume ]; then resume_service; exit $?; fi
    echo "$$" > "$DSV41_WATCHDOG_PID_FILE" || exit 1
    trap 'rm -f "$DSV41_WATCHDOG_PID_FILE"' EXIT
    run_loop ;;
  *) echo "用法: $0 {start|stop [--all]|status|restart|run|drain-stop|resume}"; exit 1 ;;
esac
