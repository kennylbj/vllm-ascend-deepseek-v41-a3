# Patches for vLLM Ascend v0.35.0rc1

Applied inside `quay.io/ascend/vllm-ascend:v0.35.0rc1-a3` by
`scripts/apply_patches.sh apply` (`container.sh up` runs it). Python only; the
prebuilt `.so` files in the image remain valid.

Baselines: **vllm-ascend v0.35.0rc1** (`4ec488863`) and **vLLM v0.35.0**
(`4cc0dd4`, series in `../vllm-4cc0dd4/`).

| File | Tree | Purpose |
|------|------|---------|
| `0001-kvpool-lookup-error.patch` | vllm-ascend | A failed Memcache lookup counts as a miss. Unpatched, the worker's error reply raises in the scheduler, which does not catch it. Also adds a send timeout and bounds the server thread join on shutdown. |
| `0002-kvpool-lookup-metrics.patch` | vllm-ascend | Keeps `vllm:ascend_store_lookup_{count,seconds}_total`. Observability only; may be dropped. |
| `../vllm-4cc0dd4/0001-deepseek-v41-encoding-safety.patch` | vLLM | Uses the stock literal-token path, renders tools-only `developer` messages, leaves the caller's `context` unchanged. |
| `../vllm-4cc0dd4/0002-deepseek-v41-effort-budgets.patch` | vLLM | Keeps `reasoning_effort` low=25 and high=50 as before the upgrade (upstream: 50 and 75). |
| `../vllm-4cc0dd4/0003-expert-map-cpu.patch` | vLLM | Format EP startup logs from one CPU list copy. |
| `../vllm-4cc0dd4/0004-dspark-runtime-evidence.patch` | vLLM | Report the first real DSpark FULL graph dispatch per worker for `make runtime-check`. |
| `0003-dspark-shard-filter.patch` | vllm-ascend | Gate whole-shard filtering on the verified 1214 mapping and log each loader's count. |
| `0004-dsa-config-scalars.patch` | vllm-ascend | Cache immutable model dimensions per builder. |
| `0005-bounded-mc2.patch` | vllm-ascend | Restrict A3 mode 1 to the validated production profile and synchronized batches of 1–192 tokens when DSV41_BOUNDED_MC2=1. Report worker paths after capture. |
| `../vllm-4cc0dd4/0005-optional-torchcodec.patch` | vLLM | Check for the parent package before probing the optional decoder. |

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
bash scripts/apply_patches.sh verify     # serve.sh runs this for every Docker launch
bash scripts/apply_patches.sh revert --force
```

After a change to either `series.conf`, recreate the container
(`bash scripts/container.sh recreate`) or revert and apply again.

All patched files are from Apache-2.0 licensed projects; see `NOTICE`.
