# Patches for vLLM Ascend v0.34.0rc1

Applied inside `quay.io/ascend/vllm-ascend:v0.34.0rc1-a3` by
`scripts/apply_patches.sh apply` (`container.sh up` runs it). Python only; the
prebuilt `.so` files in the image remain valid.

Baselines: **vllm-ascend v0.34.0rc1** (`f76408ca5`) and **vLLM v0.34.0**
(`62d4bc3`, series in `../vllm-62d4bc3/`).

| File | Tree | Purpose |
|------|------|---------|
| `0001-kvpool-lookup-error.patch` | vllm-ascend | A failed Memcache lookup counts as a miss. Unpatched, the worker's error reply raises in the scheduler, which does not catch it. Also adds a send timeout and bounds the server thread join on shutdown. |
| `0002-kvpool-lookup-metrics.patch` | vllm-ascend | Keeps `vllm:ascend_store_lookup_{count,seconds}_total`. Observability only; may be dropped. |
| `../vllm-62d4bc3/0001-deepseek-v41-encoding-safety.patch` | vLLM | Escapes control tokens in user-supplied text, renders tools-only `developer` messages, leaves the caller's `context` unchanged. |
| `../vllm-62d4bc3/0002-deepseek-v41-effort-budgets.patch` | vLLM | Keeps `reasoning_effort` low=25 and high=50 as before the upgrade (upstream: 50 and 75). |
| `0108-static-kernel-fast-reload.patch` | vllm-ascend | Validate and reload an isolated installation on all 16 A3 workers before graph capture. |
| `../vllm-62d4bc3/0003-kv-block-alignment.patch` | vLLM | Stabilize profiled A3 KV layouts by rounding down before rebuilding strides and offsets. |

The default series also includes A3 patches 0101–0107 for environment flags,
DSA metadata, packed slots, integer arithmetic, RoPE, QNorm and Engram WKV.
See [deployment and rollback](../../../docs/performance-1214.md).
The `baseline` profile disables these paths with the same installed series.
`series.original.conf` is for a clean rebuild if a patch prevents import.

## Retired with the v0.30.0rc2 series

| Patch | Why |
|-------|-----|
| `0001-envs-gates`, `0002-dsa-v41`, `0004-model-opts`, `0005-packed-cache-slot-mapping-scalar` | Performance changes written against rc2 code; not ported. Their `VLLM_ASCEND_V41_*` switches are gone. |
| `0101-kvpool-mrv2-resume`, `0102-engram-lookback-safe-address` | Covered upstream. |
| `0103-kvpool-lookup-timeout` | Receive timeout, reconnect and server polling are upstream; the remainder is `0001` and `0002` above. |

## Usage

```bash
bash scripts/apply_patches.sh status
bash scripts/apply_patches.sh check
bash scripts/apply_patches.sh apply      # idempotent
bash scripts/apply_patches.sh verify     # required on every engine launch
bash scripts/apply_patches.sh revert --force
```

For production, [stage a separate container](../../../docs/startup-a3.md) to retain the prior release.
For a disposable environment, after a change to either `series.conf`, recreate the container
(`bash scripts/container.sh recreate`) or revert and apply again.

All patched files are from Apache-2.0 licensed projects; see `NOTICE`.
