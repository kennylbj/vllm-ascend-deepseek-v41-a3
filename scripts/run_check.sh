#!/usr/bin/env bash
set -euo pipefail
SELF_DIR=$(cd "$(dirname "$0")" && pwd)
. "$SELF_DIR/common.sh"
. "$SELF_DIR/kv_offload.sh"
export DSV41_BASE_URL="${DSV41_BASE_URL:-http://127.0.0.1:$DSV41_PORT}"
export DSV41_KV_OFFLOAD DSV41_LB_MODE
dsv41_unset_proxy
case "$1" in
  checkpoint) exec python3 "$SELF_DIR/checkpoint.py" "$DSV41_MODEL" "$DSV41_RESULTS/x0ken0-1214.pin" --full ;;
  smoke) exec python3 "$DSV41_PROJECT_ROOT/tests/smoke_test.py" ;;
  acceptance|runtime-check)
    dsv41_require_profile
    if [ "$DSV41_RUNTIME" = docker ]; then
      DSV41_EXPECTED_CACHE_ID=$(bash "$SELF_DIR/serve.sh" fingerprint)
      export DSV41_EXPECTED_CACHE_ID
      bash "$SELF_DIR/container.sh" pool-health
    fi
    if [ "$1" = runtime-check ]; then
      exec timeout -k 10 300 python3 "$SELF_DIR/acceptance.py" --runtime-only
    fi
    exec timeout -k 10 1200 python3 "$SELF_DIR/acceptance.py" ;;
  hccl)
    if dsv41_find_serve_pid >/dev/null; then echo "Drain workers before HCCL probe" >&2; exit 1; fi
    export HCCL_BUFFSIZE="${DSV41_HCCL_BUFFSIZE:-1024}" HCCL_OP_EXPANSION_MODE=AIV
    exec bash "$SELF_DIR/container.sh" exec -- timeout -k 20 600 python3 -m torch.distributed.run \
      --standalone --nproc-per-node=16 "$SELF_DIR/hccl_probe.py" ;;
  serving-test)
    exec bash "$SELF_DIR/container.sh" exec -- python3 -m unittest tests.ut.test_dsv41_patches.ServingTest ;;
  bench|bench8|bench4)
    script=bench_2k.py
    case "$1" in
      bench8) script=bench_8k.py ;;
      bench4) script=bench_dual.py ;;
    esac
    if [ "$DSV41_RUNTIME" = docker ]; then
      exec bash "$SELF_DIR/container.sh" exec -- python3 "$SELF_DIR/$script"
    fi
    exec python3 "$SELF_DIR/$script" ;;
  *) exit 2 ;;
esac
