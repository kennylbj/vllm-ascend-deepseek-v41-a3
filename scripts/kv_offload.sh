#!/usr/bin/env bash
# Shared configuration for the Docker host launcher and the serving container.

dsv41_kv_supported() {
  [ "$DSV41_RUNTIME" = docker ] && [ "${DSV41_USE_V2:-1}" = 1 ] &&
    [ "${DSV41_ENABLE_PREFIX_CACHING:-1}" = 1 ]
}

if dsv41_kv_supported; then
  : "${DSV41_KV_OFFLOAD:=1}"
else
  : "${DSV41_KV_OFFLOAD:=0}"
fi
# One provider preserves the production DP4 x TP4 x 16 GiB total.
: "${DSV41_KV_POOL_GIB:=256}"
: "${DSV41_KV_PROTOCOL:=device_sdma}"
: "${DSV41_HOST_RESERVE_GIB:=128}"
: "${DSV41_KV_META_PORT:=5100}"
: "${DSV41_KV_STORE_PORT:=6100}"
: "${DSV41_KV_METRICS_PORT:=8100}"

dsv41_kv_error() {
  echo "[kv] ❌ $*" >&2
  return 1
}

# Keep inspection, teardown and dry runs available for recovery.
dsv41_require_profile() {
  [ "$DSV41_RUNTIME" = docker ] || return 0
  if [ "$DSV41_LB_MODE" != external ] || [ "$DSV41_KV_OFFLOAD" != 1 ]; then
    if [ "${DSV41_ALLOW_REDUCED_PROFILE:-0}" != 1 ]; then
      dsv41_kv_error "Docker requires external routing and KV offload. Confirm contingency with DSV41_ALLOW_REDUCED_PROFILE=1."
      return 1
    fi
    echo "WARNING: reduced profile. Full cross-rank acceptance unavailable." >&2
  fi
}

dsv41_kv_validate() {
  local port event_base
  case "$DSV41_SWA_BOUNDED_REPLAY" in
    0|1) ;;
    *) dsv41_kv_error "Invalid DSV41_SWA_BOUNDED_REPLAY, use 0 or 1"; return 1 ;;
  esac
  case "$DSV41_KV_OFFLOAD" in
    0) return 0 ;;
    1) ;;
    *) dsv41_kv_error 'DSV41_KV_OFFLOAD 必须为 0 或 1'; return 1 ;;
  esac
  if ! dsv41_kv_supported; then
    dsv41_kv_error 'KV offload 需要 Docker、Model Runner V2 和本地前缀缓存'
    return 1
  fi
  if [ -n "${DSV41_KV_DRAM_GIB_PER_WORKER+x}" ]; then
    local old="$DSV41_KV_DRAM_GIB_PER_WORKER" total="DP x TP x old"
    if [[ "$old" =~ ^[1-9][0-9]{0,3}$ ]]; then total=$((old * DSV41_DP * DSV41_TP)); fi
    dsv41_kv_error "Remove DSV41_KV_DRAM_GIB_PER_WORKER. Review DSV41_KV_POOL_GIB=$total"
    return 1
  fi
  if [[ ! "$DSV41_KV_POOL_GIB" =~ ^[1-9][0-9]{0,3}$ ]] ||
     [ "$DSV41_KV_POOL_GIB" -gt 1024 ] || [ "$DSV41_KV_PROTOCOL" != device_sdma ]; then
    dsv41_kv_error 'Require device_sdma and 1..1024 GiB per node'
    return 1
  fi
  for port in "$DSV41_KV_META_PORT" "$DSV41_KV_STORE_PORT" "$DSV41_KV_METRICS_PORT"; do
    if [[ ! "$port" =~ ^[1-9][0-9]{0,4}$ ]] || [ "$port" -lt 1025 ] || [ "$port" -gt 65535 ]; then
      dsv41_kv_error "Memcache 端口无效: ${port}（1025–65535）"
      return 1
    fi
    if [ "$port" = "$DSV41_PORT" ]; then
      dsv41_kv_error "Memcache 端口与推理服务端口冲突: $port"
      return 1
    fi
    if [ "${DSV41_LB_MODE:-internal}" = external ]; then
      event_base=${DSV41_KV_EVENTS_BASE_PORT:-5557}
      if [ "$port" = "$DSV41_DP_SUPERVISOR_PORT" ] ||
         (( port >= DSV41_DP_BASE_PORT && port < DSV41_DP_BASE_PORT + DSV41_DP )) ||
         { [ "${DSV41_KV_EVENTS:-1}" = 1 ] &&
           (( port >= event_base && port < event_base + DSV41_DP )); }; then
        dsv41_kv_error "Memcache 端口与 DP 服务或 KV events 端口冲突: $port"
        return 1
      fi
    fi
  done
  if [ "$DSV41_KV_META_PORT" = "$DSV41_KV_STORE_PORT" ] \
     || [ "$DSV41_KV_META_PORT" = "$DSV41_KV_METRICS_PORT" ] \
     || [ "$DSV41_KV_STORE_PORT" = "$DSV41_KV_METRICS_PORT" ]; then
    dsv41_kv_error 'Memcache 的三个端口必须互不相同'
    return 1
  fi
}

dsv41_kv_config_dir() {
  printf '%s/kv/%s/v035-device_sdma-%s-%s-%s-%s\n' "$DSV41_RESULTS" "$DSV41_CONTAINER" \
    "$DSV41_KV_META_PORT" "$DSV41_KV_STORE_PORT" "$DSV41_KV_METRICS_PORT" "$DSV41_KV_POOL_GIB"
}

dsv41_kv_meta_config() {
  cat <<EOF
ock.mmc.log_level = info
ock.mmc.meta_service_url = tcp://127.0.0.1:$DSV41_KV_META_PORT
ock.mmc.meta_service.config_store_url = tcp://127.0.0.1:$DSV41_KV_STORE_PORT
ock.mmc.meta_service.metrics_url = http://127.0.0.1:$DSV41_KV_METRICS_PORT
EOF
}

dsv41_kv_local_config() {
  cat <<EOF
ock.mmc.log_level = info
ock.mmc.meta_service_url = tcp://127.0.0.1:$DSV41_KV_META_PORT
ock.mmc.local_service.config_store_url = tcp://127.0.0.1:$DSV41_KV_STORE_PORT
ock.mmc.local_service.world_size = 256
ock.mmc.local_service.protocol = $DSV41_KV_PROTOCOL
ock.mmc.local_service.dram.size = ${1:-0}GB
ock.mmc.local_service.max.dram.size = ${DSV41_KV_POOL_GIB}GB
ock.mmc.local_service.hbm.size = 0GB
ock.mmc.local_service.storage.enabled = false
EOF
}

dsv41_kv_configs_match() {
  cmp -s "$1/mmc-meta.conf" <(dsv41_kv_meta_config) &&
    cmp -s "$1/mmc-local.conf" <(dsv41_kv_local_config) &&
    cmp -s "$1/mmc-local-standalone.conf" <(dsv41_kv_local_config "$DSV41_KV_POOL_GIB")
}

dsv41_kv_fingerprint() {
  { printf '%s\n' "$DSV41_RELEASE_ID" "$DSV41_INSTANCE_ID" "$(dsv41_kv_config_dir)" \
      "$DSV41_SWA_BOUNDED_REPLAY" "${DSV41_SPEC_TOKENS:-5}" "${DSV41_PREFIX_CACHE_RETENTION_INTERVAL:-4096}" \
      "$DSV41_DP" "$DSV41_TP" "${DSV41_BLOCK_SIZE:-128}"
    dsv41_kv_meta_config
    dsv41_kv_local_config
    dsv41_kv_local_config "$DSV41_KV_POOL_GIB"
  } | sha256sum | cut -d' ' -f1
}

dsv41_kv_capacity() {
  # Allow six significant digits in Prometheus scientific notation (10 ppm).
  curl --noproxy '*' --fail --silent --max-time 2 \
    "http://127.0.0.1:$DSV41_KV_METRICS_PORT/metrics" |
    awk -v gib="$1" '/^memcache_total_capacity_bytes[{]/ && /medium="dram"/ {
      count++; valid = ($2 ~ /^[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$/ &&
                         $2 >= gib * 1073741824 * 0.99999 && $2 <= gib * 1073741824 * 1.00001)
    } END {exit !(count == 1 && valid)}'
}

dsv41_kv_ready() {
  local conf
  conf=$(dsv41_kv_config_dir)
  dsv41_kv_configs_match "$conf" &&
    [ "$(head -1 "${conf%/*}/ready" 2>/dev/null)" = "$(dsv41_kv_fingerprint)" ] &&
    dsv41_kv_capacity "$DSV41_KV_POOL_GIB"
}
