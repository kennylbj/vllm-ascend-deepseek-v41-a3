#!/usr/bin/env bash
# Compatibility command. No global process selection on shared nodes.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
. "$here/common.sh"
dry=0
action=(stop --all)
for arg in "$@"; do
  case "$arg" in
    --dry-run) dry=1 ;;
    --only-vllm) action=(drain-stop) ;;
    *) echo "Only scoped cleanup is supported. Use make stop." >&2; exit 2 ;;
  esac
done
if [ "$dry" = 1 ]; then
  for pid in $(dsv41_instance_pids); do echo "[dry-run] kill -TERM $pid"; done
  exit 0
fi
exec bash "$here/watchdog.sh" "${action[@]}"
