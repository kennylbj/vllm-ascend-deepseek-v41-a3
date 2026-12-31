#!/usr/bin/env bash
# One controller for the Make targets, systemd and manual deployments.
# "stop" detaches monitoring for compatibility. "stop --all" drains the group.
set -uo pipefail

SELF_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=common.sh
. "$SELF_DIR/common.sh"
. "$SELF_DIR/kv_offload.sh"

unset deadline
# Bound external startup calls, including docker exec and the decode check.
# Outside startup use normal command timeouts.
run_script() {
  local -a command=(bash "$@")
  if [ -n "${deadline:-}" ]; then
    local left=$((deadline - SECONDS))
    (( left > 0 )) || return 124
    command=(timeout -k 5 "$left" "${command[@]}")
  fi
  # Redirect only the external command. Redirecting the shell function would
  # hide the monitor's own lock descriptor from stop during long probes.
  if [ "$1" = "$SELF_DIR/container.sh" ] && [ "${2:-}" = up ]; then
    "${command[@]}"
  else
    "${command[@]}" 8>&-
  fi
}

pool_healthy() {
  [ "$DSV41_KV_OFFLOAD" = 0 ] || run_script "$SELF_DIR/container.sh" pool-health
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

mkdir -p "$LOG_DIR" "$DSV41_RESULTS" "$DSV41_PID_DIR" || exit 1
STATE_FILE="$DSV41_PID_DIR/$DSV41_INSTANCE_ID.status"
RUN_FILE="$DSV41_PID_DIR/$DSV41_INSTANCE_ID.run"
ROUTER_LOG="${DSV41_ROUTER_LOG:-$DSV41_RESULTS/router.log}"
phase=initializing
started=$(date +%s)

publish() {
  phase=$1
  printf '%s %s %s %s %s\n' "$$" "$phase" "$started" "$DSV41_GPU_MEM_UTIL" "$DSV41_BOUNDED_MC2" \
    > "$STATE_FILE.$$" && mv -f "$STATE_FILE.$$" "$STATE_FILE"
}

current_log() {
  local run key
  [ -s "$RUN_FILE" ] && read -r run key < "$RUN_FILE" &&
    [[ "$run" =~ ^dsv41rc1-[0-9]{8}_[0-9]{6}-[0-9]+$ ]] &&
    echo "$DSV41_RESULTS/serve_$run.log"
}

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
  local status limit=${2:-3}
  if [ -n "${deadline:-}" ]; then
    (( SECONDS < deadline )) || return 1
    if (( limit > deadline - SECONDS )); then limit=$((deadline - SECONDS)); fi
  fi
  status=$(curl -s --noproxy '*' --max-time "$limit" -o /dev/null -w '%{http_code}' "$1") &&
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
  [ "$(readlink -f "$script")" = "$SELF" ] &&
    [ "/proc/$pid/fd/8" -ef "$DSV41_WATCHDOG_PID_FILE.lock" ]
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
  local pid
  for pid in "$(dsv41_find_serve_pid || true)" "$(dsv41_find_router_pid || true)"; do
    [ -n "$pid" ] || continue
    if ! dsv41_owned_pid "$pid"; then
      log "Cannot verify ownership of pid=$pid for $DSV41_INSTANCE_ID. Check the previous deployment."
      return 1
    fi
  done
}

# ---- start / stop ----------------------------------------------------------
# Only inspect the log selected by the run pointer for this launch.
startup_progress() {
  local file=$1 next
  [ -s "$file" ] || return 0
  next=$(LC_ALL=C awk '
    /NPU out of memory|torch.OutOfMemoryError/ {print "OOM"; exit}
    /WorkerProc hit an exception|Engine core initialization failed/ {print "worker-failure"; exit}
    /Launching vLLM DP Servers/ {stage="supervisor"}
    /Loading model|DSV41_DRAFT_LOAD|Model loading took/ {stage="weights"}
    /Available KV cache memory|NPU KV cache size/ {stage="kv"}
    /JIT kernel warmup/ {stage="warmup"}
    /Capturing CUDA graphs|DSV41_MC2/ {stage="capture"}
    END {if (stage) print stage}' "$file") || return 1
  next=${next%%$'\n'*}
  case "$next" in
    OOM) log "NPU out of memory during startup. See $file"; return 1 ;;
    worker-failure) log "Worker failed. See $file"; return 1 ;;
    "") return 0 ;;
  esac
  if [ "$phase" != "$next" ]; then publish "$next" || return 1; log "$phase"; fi
}

startup_snapshot() {
  local pid=$1 limit=$((deadline - SECONDS))
  [ "$limit" -gt 0 ] && [ -n "$pid" ] && dsv41_owned_pid "$pid" || return 0
  if (( limit > 8 )); then limit=8; fi
  # Never signal a stalled process or expose its environment in diagnostics.
  timeout -k 1 "$limit" bash -c '
    ps -p "$1" --ppid "$1" -o pid,ppid,etime,stat,pcpu,rss,wchan,comm
    if [ -d "$2/cache" ]; then
      df -h "$2/cache"
      df -i "$2/cache"
    fi
    for process in "$1" $(ps --ppid "$1" -o pid=); do
      if [ -r "/proc/$process/stack" ]; then
        echo "Kernel stack pid=$process"
        cat "/proc/$process/stack" 2>/dev/null || :
      fi
    done
    if command -v npu-smi >/dev/null; then npu-smi info; fi
  ' snapshot "$pid" "$DSV41_STATE_DIR" 8>&- >&2 || :
}

start_service() {
  local deadline=$((SECONDS + DSV41_STARTUP_TIMEOUT)) file="" previous pid pause
  local missing_since=-1 last_change=$SECONDS size=0 bytes
  started=$(date +%s)
  check_endpoint_owners || return 1
  if [ "$DSV41_RUNTIME" = docker ] && [ "$DSV41_LB_MODE" = external ]; then
    touch "$DSV41_DRAIN_FILE" || return 1
  fi
  previous=$(current_log || true)
  dsv41_cleanup_residual || return 1
  if [ "$DSV41_RUNTIME" = docker ]; then
    publish container || return 1
    run_script "$SELF_DIR/container.sh" up >> "$LOG_FILE" 2>&1 || return 1
  fi
  publish launcher || return 1
  run_script "$SERVE_SCRIPT" >> "$LOG_FILE" 2>&1 || {
    log "Launcher failed or timed out (exit $?). See $LOG_FILE"
    return 1
  }
  file=$(current_log || true)
  if [ "$file" = "$previous" ]; then file=""; fi
  publish imports || return 1
  log "Submitted MC2=$DSV41_BOUNDED_MC2 utilization=$DSV41_GPU_MEM_UTIL log=${file:-$LOG_FILE}"
  while (( SECONDS < deadline )); do
    startup_progress "$file" || return 1
    if [ "$DSV41_RUNTIME" = docker ] && [ "$DSV41_LB_MODE" = external ]; then
      if ranks_ready; then
        publish admission || return 1
        admit_service || return 1
        break
      fi
    elif is_healthy; then
      break
    fi
    pid=$(dsv41_find_serve_pid || true)
    if [ -z "$pid" ]; then
      if (( missing_since < 0 )); then missing_since=$SECONDS; fi
      if [ -s "$DSV41_SERVE_PID_FILE" ] || (( SECONDS - missing_since >= DSV41_STARTUP_FAIL_FAST )); then
        log "Supervisor exited. See ${file:-$LOG_FILE}"
        return 1
      fi
    else
      missing_since=-1
    fi
    if [ -f "$file" ]; then
      bytes=$(wc -c < "$file")
      if (( bytes != size )); then last_change=$SECONDS; size=$bytes; fi
    fi
    if (( SECONDS - last_change >= DSV41_STARTUP_FAIL_FAST )); then
      log "No startup progress in $phase. See ${file:-$LOG_FILE}"
      startup_snapshot "$pid"
      last_change=$SECONDS
    fi
    pause=$((deadline - SECONDS))
    if (( pause > DSV41_STARTUP_POLL )); then pause=$DSV41_STARTUP_POLL; fi
    if (( pause > 0 )); then sleep "$pause" 8>&-; fi
  done
  if (( SECONDS >= deadline )) || ! publish ready; then
    if [ "$DSV41_RUNTIME" = docker ] && [ "$DSV41_LB_MODE" = external ]; then
      touch "$DSV41_DRAIN_FILE" || dsv41_stop_router
    fi
    if (( SECONDS >= deadline )); then
      log "Startup timeout in $phase. See ${file:-$LOG_FILE}"
    else
      log "Cannot publish readiness to $STATE_FILE"
    fi
    return 1
  fi
  log "服务已就绪 ($HEALTH_URL)"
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
  ranks_ready && admit_service
}

admit_service() {
  [ "$DSV41_RUNTIME" = docker ] && [ "$DSV41_LB_MODE" = external ] &&
    [ -e "$DSV41_DRAIN_FILE" ] || return 1
  # runtime-check verifies the pool before probing authenticated decode.
  run_script "$SELF_DIR/run_check.sh" runtime-check &&
    ranks_ready && probe_ok "http://127.0.0.1:$DSV41_PORT/router/drained" &&
    pool_healthy || return 1
  rm -f "$DSV41_DRAIN_FILE" || return 1
  if ! is_healthy || { [ -n "${deadline:-}" ] && (( SECONDS >= deadline )); }; then
    touch "$DSV41_DRAIN_FILE" || dsv41_stop_router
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
    if [ "$DSV41_LB_MODE" = external ]; then dsv41_stop_router; else stop_service; fi
    return 1
  fi
}

drain_router() {
  [ "$DSV41_LB_MODE" = external ] || return 0
  if ! touch "$DSV41_DRAIN_FILE"; then
    log "Cannot publish drain marker, closing router immediately"
    dsv41_stop_router || return 1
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
    dsv41_stop_router || return 1
  fi
  pid=$(dsv41_find_serve_pid || true)
  if [ -n "$pid" ]; then
    dsv41_owned_pid "$pid" || return 1
    log "停止服务 pid=$pid"
    kill "$pid" 2>/dev/null || true
    local i
    for i in $(seq 1 30); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 2
    done
  fi
  if [ "$DSV41_RUNTIME" != docker ]; then dsv41_stop_router; fi
  dsv41_cleanup_residual
}

restart_service() {
  stop_service || return 1
  start_service
}

# ---- main loop -------------------------------------------------------------
run_loop() {
  log "watchdog 启动 (port=$DSV41_PORT, health=$HEALTH_URL, interval=${DSV41_CHECK_INTERVAL}s, grace=${DSV41_GRACE_PERIOD}s)"
  if dsv41_find_serve_pid >/dev/null; then
    check_endpoint_owners || return 1
    # Never adopt a stale engine or start a second copy over a loading one.
    if ! is_healthy || { [ "$DSV41_RUNTIME" = docker ] &&
         ! run_script "$SELF_DIR/run_check.sh" runtime-check; }; then
      log "Existing engine is unhealthy or stale. Use make restart."
      if [ "$DSV41_LB_MODE" = external ]; then drain_router; fi
      return 1
    fi
    publish ready || return 1
  elif ! start_service; then
    log "Initial startup failed during $phase. Check $LOG_FILE"
    return 1
  fi
  monitor
}

monitor() {
  local unhealthy_since=0 pool_attempts=0 recovering=0 healthy_since=-1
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
        sleep "$DSV41_FAILURE_COOLDOWN" 8>&-
      fi
      continue
    fi
    if is_healthy; then
      if (( healthy_since < 0 )); then healthy_since=$SECONDS; fi
      if (( SECONDS - healthy_since >= DSV41_RECOVERY_STABLE_SECONDS )); then
        pool_attempts=0
      fi
      [ "$unhealthy_since" -ne 0 ] && log "服务恢复健康"
      unhealthy_since=0
      sleep "$DSV41_CHECK_INTERVAL" 8>&-
      continue
    fi

    healthy_since=-1
    local pid
    pid=$(dsv41_find_serve_pid || true)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      local age limit
      age=$(ps -o etimes= -p "$pid" 2>/dev/null | tr -d ' ')
      limit=$DSV41_GRACE_PERIOD
      if [ "$unhealthy_since" -eq 0 ]; then
        unhealthy_since=$(date +%s)
        log "服务进程在 (pid=$pid, age=${age:-?}s) 但 /health 异常, 进入 ${limit}s 宽限"
      fi
      local elapsed=$(( $(date +%s) - unhealthy_since ))
      if [ "$elapsed" -lt "$limit" ]; then
        sleep "$DSV41_CHECK_INTERVAL" 8>&-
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
      log "Restart failed during $phase. Keep ingress closed."
      return 1
    fi
  done
}

# ---- commands --------------------------------------------------------------
preflight() {
  dsv41_require_profile || return 1
  bash "$SERVE_SCRIPT" print-args >/dev/null || return 1
  [ "$DSV41_RUNTIME" = docker ] || return 0
  if [ -z "$DSV41_API_KEY" ] || [ "$DSV41_API_KEY" = change-me-to-a-long-random-string ]; then
    log "Set DSV41_API_KEY before starting the production watchdog"
    return 1
  fi
  if [ ! -s "$DSV41_RESULTS/x0ken0-1214.pin" ]; then
    log "Missing checkpoint pin. Run make checkpoint in this deployment first."
    return 1
  fi
}

wait_ready() {
  local pid=$1 owner state since util mc2 last="" deadline=$((SECONDS + DSV41_STARTUP_TIMEOUT + 10))
  while (( SECONDS < deadline )) && kill -0 "$pid" 2>/dev/null; do
    if [ -s "$STATE_FILE" ] && read -r owner state since util mc2 < "$STATE_FILE" && [ "$owner" = "$pid" ]; then
      if [ "$last" != "$state" ]; then
        echo "$state ($(( $(date +%s) - since ))s, MC2=$mc2, utilization=$util)"
        last=$state
      fi
      case "$state" in
        ready)
          is_healthy && return 0
          log "Watchdog is running but public health failed. Check make status."
          return 1 ;;
        failed*) break ;;
      esac
    fi
    sleep 1
  done
  log "Startup failed or timed out (${last:-launcher}). See $LOG_FILE"
  return 1
}

cmd_start() {
  local existing pid expected
  existing=$(find_watchdog_pid || true)
  if [ -n "$existing" ]; then
    echo "watchdog 已在运行 (pid=$existing)"
    if [ ! -s "$DSV41_WATCHDOG_PID_FILE" ]; then
      echo "$existing" > "$DSV41_WATCHDOG_PID_FILE" || return 1
    fi
    if [ -s "$RUN_FILE" ]; then
      expected=$(bash "$SERVE_SCRIPT" fingerprint) || return 1
      if [ "$(awk '{print $2}' "$RUN_FILE")" != "$expected" ]; then
        log "Launch configuration changed. Use make restart."
        return 1
      fi
    fi
    wait_ready "$existing"
    return
  fi
  if systemctl is-active --quiet dsv41-container.service 2>/dev/null; then
    log "Already managed by dsv41-container.service"
    return 1
  fi
  if [ "${1:-}" != restarted ]; then preflight || return 1; fi
  # Hand the held lock to the child. Neither vLLM nor the router inherits it.
  if [ ! /proc/$$/fd/8 -ef "$DSV41_WATCHDOG_PID_FILE.lock" ]; then
    exec 8>"$DSV41_WATCHDOG_PID_FILE.lock" || return 1
  fi
  flock -n 8 || { log "Lifecycle operation in progress"; return 1; }
  rm -f "$STATE_FILE" || return 1
  nohup bash "$SELF" run </dev/null >> "$LOG_FILE" 2>&1 &
  pid=$!
  exec 8>&-
  echo "watchdog pid=$pid log=$LOG_FILE"
  [ "${1:-}" = --background ] || wait_ready "$pid"
}

cmd_stop() {
  local pid
  pid=$(find_watchdog_pid || true)
  if [ -n "$pid" ]; then
    if watchdog_matches "$pid"; then kill "$pid" 2>/dev/null || true; fi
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
  stop_service || return 1
  if [ "$DSV41_RUNTIME" = docker ]; then bash "$SELF_DIR/container.sh" down || return 1; fi
  publish stopped
}

cmd_status() {
  local owner state since util mc2 port ready=0
  if [ -s "$STATE_FILE" ] && read -r owner state since util mc2 < "$STATE_FILE"; then
    echo "last state=$state ($(( $(date +%s) - since ))s, MC2=$mc2, utilization=$util)"
    case "$state" in failed*) tail -n 5 "$LOG_FILE" ;; esac
  fi
  echo "watchdog=$(find_watchdog_pid || echo stopped) vllm=$(dsv41_find_serve_pid || echo stopped) router=$(dsv41_find_router_pid || echo stopped)"
  if [ "$DSV41_LB_MODE" = external ]; then
    for ((port=DSV41_DP_BASE_PORT; port<DSV41_DP_BASE_PORT+DSV41_DP; port++)); do
      if probe_ok "http://127.0.0.1:$port/health"; then ready=$((ready + 1)); fi
    done
    echo "ranks=$ready/$DSV41_DP"
  fi
  if is_healthy; then echo "health HTTP 200"; else echo "health unavailable"; fi
}

cmd_logs() {
  local files=("$LOG_FILE" "$DSV41_PID_DIR/$DSV41_INSTANCE_ID.serve.log")
  if [ "$DSV41_LB_MODE" = external ]; then files+=("$ROUTER_LOG"); fi
  exec tail -n 40 -F "${files[@]}"
}

cmd_restart() {
  preflight && cmd_stop_all && cmd_start restarted
}

# Sourcing supports isolated failure-path tests without spawning real services.
if [ "${BASH_SOURCE[0]}" != "$0" ]; then return 0; fi
if [ "${STOP:-0}" = 1 ] || [ "${STATUS:-0}" = 1 ] || [ "${ROUTER_RESTART:-0}" = 1 ]; then
  log "Unset STOP, STATUS and ROUTER_RESTART before invoking the watchdog"
  exit 1
fi
case "${1:-status}" in
  start)
    case "${2:-}" in
      ""|--background) cmd_start "${2:-}" ;;
      *) echo "Usage: watchdog.sh start [--background]" >&2; exit 2 ;;
    esac ;;
  logs) cmd_logs ;;
  stop)
    if [ "$#" = 1 ]; then cmd_stop
    elif [ "$#" = 2 ] && [ "$2" = --all ]; then cmd_stop_all
    else echo "Usage: watchdog.sh stop [--all]" >&2; exit 2; fi ;;
  status)  cmd_status ;;
  restart) cmd_restart ;;
  run|launch|drain-stop|resume)
    if [[ ! "$DSV41_DRAIN_TIMEOUT" =~ ^[1-9][0-9]{0,5}$ ||
          ! "$DSV41_RECOVERY_STABLE_SECONDS" =~ ^[1-9][0-9]{0,5}$ ]]; then
      log "Drain and recovery intervals must be positive seconds (up to six digits)"
      exit 1
    fi
    if [ ! /proc/$$/fd/8 -ef "$DSV41_WATCHDOG_PID_FILE.lock" ]; then
      exec 8>"$DSV41_WATCHDOG_PID_FILE.lock" || exit 1
    fi
    flock -n 8 || { log "Watchdog already running"; exit 1; }
    if [ "$1" = drain-stop ]; then stop_service; exit $?; fi
    dsv41_require_profile || exit 1
    if [ "$1" = resume ]; then resume_service; exit $?; fi
    if [ "$1" = launch ] || [ -n "${INVOCATION_ID:-}" ]; then preflight || exit 1; fi
    if [ "$1" = launch ]; then
      if ! start_service; then publish "failed-$phase"; exit 1; fi
      exit 0
    fi
    echo "$$" > "$DSV41_WATCHDOG_PID_FILE" || exit 1
    trap 'rm -f "$DSV41_WATCHDOG_PID_FILE"' EXIT
    publish initializing || exit 1
    if ! run_loop; then publish "failed-$phase"; exit 1; fi ;;
  *) echo "用法: $0 {start [--background]|stop [--all]|status|logs|restart|run|drain-stop|resume}"; exit 1 ;;
esac
