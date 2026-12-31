#!/usr/bin/env bash
# No host credentials, model files, accelerator devices or network.
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/common.sh
test "$(docker image inspect --format '{{.Os}}/{{.Architecture}} {{.Id}}' "$DSV41_IMAGE")" = "linux/arm64 $DSV41_RELEASE_ID"
docker run --rm --pull=never --network none --platform linux/arm64 \
  -v "$PWD/scripts:/input/scripts:ro" -v "$PWD/tests:/input/tests:ro" \
  -v "$PWD/config/dsv41.docker.env.example:/input/config/dsv41.docker.env.example:ro" \
  -v "$PWD/Makefile:/input/Makefile:ro" -v "$PWD/examples:/input/examples:ro" \
  --entrypoint bash "$DSV41_RELEASE_ID" -ec '
    mkdir /check
    cp -r /input/. /check
    cd /check
    export DSV41_ROOTFS=/ HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
    make lint test
    bash tests/ut/image_check.sh
    ATEN_CPU_CAPABILITY=default python3 -m tests.ut.image_cpu'
