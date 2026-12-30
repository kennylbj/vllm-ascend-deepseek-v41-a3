# Changelog

All notable changes to this deployment project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Atlas A3 v0.35.0rc1

- Fix the missing `_model_dim` on generic DSA warmup and FlashMLA draft builders. Exercise the installed builder hierarchy, DSpark loader and both MoE communication shapes offline. Recreate containers that applied the previous DSA patch as described in the [deployment guide](docs/production-perf.md).

- Enable bounded Fused MC2 in the production Docker template with independent container, instance, cache, log and PID paths. The [manual watchdog workflow](docs/production-perf.md) starts a cold deployment once and supports draining and stopping the group with `stop --all`.
- Set the default context to 425984 tokens and the Docker host memory reserve to 64 GiB. Newly prepared production configurations use the new reserve and leave the rollback configuration intact.
- Limit native W4A8 Fused MC2 to synchronized batches of 1–192 tokens on the 425984-token production profile. Keep ALLTOALL above that boundary, disable shared expert overlap and verify kernel files, model geometry, worker dispatches and KV capacity.
- Decode internal tokenizer responses with msgspec and report per-rank load, DSpark acceptance and planned external KV reads.
- Add a [single-cutover launcher](docs/automated-cutover.md) with a pre-drain compatibility check, an independent container, a recorded rollback target and a verified watchdog handoff.
- Preserve text affinity for empty media options, charge streamed prefill until generation begins, and expose per-rank estimates alongside engine token-source counters.
- Filter DSpark shards only after verifying the 1214 mappings, cache immutable attention dimensions, isolate compiled artifacts by runtime and avoid probing a missing torchcodec parent package.
- Add a read-only DP4 and gateway report and an isolated mixed-load option to the existing benchmark.

- Accept the four unindexed 1×1 Engram placeholders in x0ken0's `engram_extra.safetensors`. Keep the full embedding checks and SHA-256 verification. Report the shard, tensor, expected shape and dtype on mismatch.

- Default the standalone KV pool to 256 GiB per node to preserve the production 16 GiB × 16 worker allocation. Keep 128 GiB of host reserve.

- Close the router if drain or pool invalidation fails. Preserve the KV pool when Docker cannot confirm worker shutdown.
- Guard Docker parameter changes with `make drain-stop` and `make resume`. Verify the supervisor, router, ranks, launch settings and cached token coverage.
- Require private service-owned configuration files and explicit approval of reduced Docker profiles. Keep bounded replay disabled by default.

- Pin the ARM64 image, P253 runtime and both source revisions. Keep the deployed x0ken0 1214 W4A8 checkpoint, verify the assembled release and separate the compilation cache.
- Replace embedded worker DRAM with one supervised standalone provider. Review the node total, HDK, HCCS, LingQu and host capacity before enabling it.
- Rebase lookup fault handling and metrics. Preserve effort budgets and tools-only developer turns, protect caller context, use native literal token handling and format the expert map on CPU.
- Align router tokenization and update streaming, DSpark metrics and acceptance probes. See [cutover and rollback](docs/upgrade-v0.35.0rc1-plan.md).

- Keep credentials out of launcher arguments, restrict extra options and recheck host capacity before every Docker load.
- Gate pool recovery on stream drain and per-worker DSpark evidence. Bound retries, supervise the watchdog in the foreground and verify cache retrieval against changed records and cold controls.
- Add `DSV41_SWA_BOUNDED_REPLAY` (default `0`), distinct compile caches, pool compatibility checks and DP4 per-rank benchmarks. See [offline results](docs/v035-offline-results.md).

## Previous v0.34.0rc1 baseline

Upgrade to **vLLM Ascend v0.34.0rc1** (`f76408ca5`) with vLLM v0.34.0 (`62d4bc3`),
CANN 9.3.0. Checked offline only; not yet run on an NPU. Cutover steps:
`docs/upgrade-v0.34.0rc1-optimized.md`.

### Changed

- Default image and rootfs names are `v0.34.0rc1`. The native rootfs runtime is not
  validated on this version.
- Sliding-window prefix-cache checkpoints are sparse:
  `DSV41_PREFIX_CACHE_RETENTION_INTERVAL=4096` (new). `serve.sh` also passes
  `--no-swa-bounded-replay`; both differ from the upstream defaults.
- `serve.sh` verifies the patch record before starting with KV offload.
- `DSV41_USE_V2=0` is rejected: only Model Runner V2 remains.
- `doctor.sh` checks the shards listed in the weight index instead of a fixed count.

### Removed

- Patches `0001`/`0002`/`0004`/`0005` and the six `VLLM_ASCEND_*` gates, including the
  gate pinning in `patch_install.py`.
- Patches `0101` and `0102` (covered upstream).
- The jemalloc preload (upstream removed jemalloc from the image).

### Patches kept, rewritten for the new base

- A failed Memcache lookup counts as a miss; lookup metrics keep their names.
- V4.1 prompt encoding safety; `reasoning_effort` low/high stay at 25/50.

## [0.3.0] — 2026-11-04

Driven by the first production test (4 h of `serve_*.log`, a 10-minute router capture):
no clear gain over the baseline and strongly fluctuating output tok/s. The logs showed
the router's cache tracking was fine (affinity 95%, window hit rate 81–91%) but that
(a) throughput is dominated by DP2+EP lockstep stalls caused by long prefill chunks and
(b) one rank can be KV-saturated for an hour while request counts look balanced.

### Added

- **`cost` routing policy (default)** in `scripts/prefix_router.py`: each rank is scored in
  tokens — uncached prompt + queued prefill + a penalty for a KV-saturated / queueing rank
  (scraped from `vllm:kv_cache_usage_perc` / `vllm:num_requests_waiting`). New settings
  `DSV41_ROUTER_POLICY|KV_HIGH|SAT_PENALTY|PREFILL_WEIGHT|LOAD_INTERVAL`;
  `DSV41_ROUTER_POLICY=legacy` restores the request-count / `--max-skew` behaviour
  (router-only restart: `ROUTER_RESTART=1`).
- `/router/stats`: per-rank `inflight_tokens`, `pending_prefill`, `kv_usage`, `waiting`, and
  `policy`, `spills`, `sat_avoid`, `digest_evicted`, `digest_resets`.
- `scripts/analyze_serve_log.py` (+ `make analyze`): read-only serve-log analysis — stalled /
  healthy window shares, rank-to-rank lockstep coupling, engine step time, stall vs prefill
  activity, per-bucket KV / queue / hit rate / uncached prefill.
- `tests/test_router_proxy.py` (fake vLLM ranks), `tests/test_analyze_serve_log.py`; router
  logic tests now cover the cost policy, metrics parsing, digest bounds and a 12×128-token
  KV-event fuzz against an oracle.
- `docs/performance.md` §7 (DP lockstep and prefill stalls, with the measured numbers).

### Changed

- **Default `DSV41_MAX_NUM_BATCHED_TOKENS` is 8192** (the example env files used 16384; `serve.sh`
  already fell back to 8192). With DP2+EP lockstep a 16384-token prefill chunk stalls decode on
  both ranks for ~2.5 s, and 8192 frees ~3 GiB/die for KV. Not yet measured at 8192 — the
  benchmark tables in `docs/performance.md` were taken at 16384 and are labelled as such.
  An explicit value in your local env file still wins; changing it is a cold start.

### Fixed

- Digest table bound counted **cumulative inserts**, so a rank forgot every cached prefix
  after ~200k new blocks (about once per rank in the analysed 4 h run). It now bounds the
  live set and evicts the oldest 10% on overflow.
- A client that left (timeout) made the failed response write look like an upstream error,
  so the whole request was **re-run on the other rank**; a failure after the response had
  started could also be replayed. Retries now happen only before any byte reaches the client.
- Stale keep-alive connections (`Broken pipe`, router 120 s vs uvicorn 5 s): router keep-alive
  is 4 s and a dead pooled connection is retried once on the **same** rank before failing over
  (failing over meant a full re-prefill without the cache).
- `min()` on an empty list (HTTP 500) when the rank holding the prefix was marked unhealthy.
- `/tokenize` is spread over the healthy ranks instead of always hitting rank 0.

## [0.2.0] — 2026-11-03

### Added

- **Docker runtime** (`DSV41_RUNTIME=docker`, default stays `native`) for air-gapped
  nodes and hosts whose glibc is older than the image's (e.g. Kylin V10, glibc
  2.28): `scripts/container.sh` creates a long-lived `--privileged --net=host
  --ipc=host --pid=host` container from the locally loaded image, mounts the host
  Ascend driver, the model (same path) and state dirs. `serve.sh` and
  `apply_patches.sh` re-execute themselves inside it; watchdog / kill_vllm /
  doctor stay on the host (shared PID namespace).
- `config/dsv41.docker.env.example`, `systemd/dsv41-container.service`,
  `docs/offline-deployment.md`, `make container-*` / `make probe`.
- `DSV41_PROBE=1 bash scripts/serve.sh` and `doctor.sh --probe`: import
  torch_npu / vllm_ascend with the serving environment and count NPUs.
- Offline defaults in `serve.sh` (`DSV41_OFFLINE=1`: `HF_HUB_OFFLINE`,
  `TRANSFORMERS_OFFLINE`, `VLLM_NO_USAGE_STATS`, …).
- `--enable-prompt-tokens-details` (`DSV41_ENABLE_PROMPT_TOKENS_DETAILS=1`).
- `tests/test_container.py`; a Python 3.7 syntax check in `make lint` and CI.

### Changed

- **Default `--max-model-len` is now 360448** (was 1048576; 2816 × 128, aligned to
  the 128-token block size). Capacity numbers in
  the docs were measured at 1M and are labelled as such.
- **Cleanup is scoped to this deployment.** `serve.sh` tags every process it
  launches (`DSV41_PROC_TAG`); watchdog restarts, `STOP=1` and `kill_vllm.sh`
  only touch tagged processes / the serve process tree, never other vLLM or NPU
  jobs on the node. `DSV41_CLEAN_ALL_VLLM` now defaults to `0` and
  `kill_vllm.sh --all` restores the old machine-wide behaviour.
- `serve.sh` no longer builds `//usr/local/...` paths when `DSV41_ROOTFS=/`.

## [0.1.1] — 2026-11-01

### Fixed

- Regenerate `0002-dsa-v41.patch` from the runtime-verified rootfs diff; the
  previously hand-edited revision did not apply to a pristine rc2 tree.
- Detect partially applied patch series instead of treating `envs.py` alone as
  proof that every patch is applied. Patch state now combines per-patch markers,
  forward/reverse `git apply --check` and a gate-normalised content heuristic.
- Pin the Engram WKV gate in `model.py` as well as `engram/layer.py`; both read
  the same switch and a mismatch breaks weight sharding.
- Refuse to start a second instance on an occupied port unless explicitly
  allowed.
- Auto-detect the rootfs Python and CANN directories while keeping override
  variables.
- `serve.sh run` now preserves the Python PID and signal handling.
- Watchdog: detect duplicate/stale instances, fail fast on deterministic startup
  failures, and avoid killing a server that is still inside its cold-start
  window when attached manually.
- `kill_vllm.sh`: add `--port`, accept `ss` or `netstat`.
- Benchmarks: fix completion-token double counting in the 8K script.

### Added

- `scripts/doctor.sh` read-only preflight.
- `scripts/patch_utils.py` and offline unit tests for patch state and OCI
  extraction.
- GitHub Actions CI, `.editorconfig`, `make test`, `make doctor`.
- Setup skips extraction only when the recorded image provenance matches;
  Python site-packages `.so` execute bits are restored too.
- Troubleshooting notes for two benign rc2 warnings (missing KDA Triton
  `causal_conv1d_update_npu` and CUDA-only `vllm._deepselect_C`).

## [0.1.0] — 2026-11-01

### Added

- Reproducible, Docker-free rootfs extraction from
  `quay.nju.edu.cn/ascend/vllm-ascend:v0.30.0rc2-a3` (linux/arm64), including
  OCI whiteout handling, SHA-256 verification, resumable layers and execute-bit
  restoration.
- Production launcher for DeepSeek-V4.1-Flash-1017-w8a8 with DP2/TP8 expert
  parallel, Model Runner V2, DSpark speculative decoding (K=5),
  `FULL_DECODE_ONLY` with 37 graph buckets, 1M context, prefix caching and
  Engram CPU offload.
- Patch series (4 patches) and six optimization gates pinned to default `1` so
  spawn workers actually enable them.
- Health-check watchdog with grace period, restart and log rotation.
- Thorough cleanup script for vLLM processes and NPU worker residue.
- 2K throughput and 8K speculative-decoding benchmarks.
- Smoke test, OpenAI/curl examples, optional systemd units.
- Deployment, architecture, performance, patch and troubleshooting docs.

### Notes

- Reference throughput on one 8×Ascend 910C node: 69.8 tok/s single stream,
  1307.9 tok/s aggregate at concurrency 32 (2K prompt / 256 output).

[0.1.1]: https://example.invalid/vllm-ascend-deepseek-v41-a3/releases/tag/v0.1.1
[0.1.0]: https://example.invalid/vllm-ascend-deepseek-v41-a3/releases/tag/v0.1.0
