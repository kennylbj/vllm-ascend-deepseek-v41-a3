#!/usr/bin/env bash
# Image-only exec wrapper. Source vendor scripts before enabling nounset.
set -e
cann=/usr/local/Ascend/cann-9.3.0.P253
# shellcheck disable=SC1091
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# shellcheck disable=SC1091
source "$cann/share/info/ascendnpu-ir/bin/set_env.sh"
# shellcheck disable=SC1091
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
[[ "$(readlink -f "$ASCEND_HOME_PATH")" == "$cann" && -d "$ATB_HOME_PATH" ]] ||
  { echo "Unexpected CANN/ATB environment" >&2; exit 1; }
export PYTHONPATH="/vllm-workspace/vllm-ascend:/vllm-workspace/vllm:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="/usr/local/python3.12.13/lib/python3.12/site-packages/memcache_hybrid/lib:${LD_LIBRARY_PATH:-}"
exec "$@"
