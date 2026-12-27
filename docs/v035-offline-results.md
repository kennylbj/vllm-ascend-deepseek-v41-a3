# Offline validation of v0.35.0rc1-a3

**Decision — hold production traffic until the [A3 cutover gates](upgrade-v0.35.0rc1-plan.md#7-single-cutover-with-rollback) pass.** These results cover a main-based deployment of x0ken0 1214 W4A8. They do not establish model quality, memory feasibility or throughput.

## Environment

The source baseline was `main` at `e37ce92a7cb201d56abb388a212632d1239d32a5`. The test runtime was the local Linux ARM64 image `quay.io/ascend/vllm-ascend:v0.35.0rc1-a3`, ID `sha256:154016730f23aa39fc0e3957ce84dec51dd81160620305e0ee17df3d277b6561`. Its source commits, package inventory and CANN 9.3.0.P253 are recorded in the [plan](upgrade-v0.35.0rc1-plan.md#1-evidence-and-scope).

Tests used disposable container layers under ARM64 emulation with pulls and external networking disabled. No host accelerator devices, production secrets or live service were used. The test suites ran separately, with the general suite split by module and affected tests rerun after fixes. To repeat the suites sequentially on a machine with this image, run `make image-test`. That target mounts only the scripts, tests, examples and Makefile. The separate public checkpoint metadata comparison requires the x0ken0 metadata.

## Results

**133 distinct Linux ARM64 tests passed**, counting each test once. The lifecycle, metadata and configuration checks below are additional checks outside that count.

| Check | Result and scope |
|---|---|
| Host | Shell parsing, Python compilation and Python 3.7 syntax check passed. Of 56 checks, 52 passed. Four skips covered two Linux process tests and the two router modules missing local dependencies. The Linux image includes those dependencies. The updated log analyzer produced byte-identical output to main on the existing four-rank December 17 log. |
| Image | Lint passed. **118 general tests passed with no skips** across the module runs. This includes 117 in the split suite and one added backend-read regression. Checks cover Docker argument construction, scoped process cleanup, pool lifecycle with simulated Docker and metrics, patch transactions, router HTTP streams, KV event handling, log parsing, stream counters and checkpoint guards. All three benchmark CLIs loaded with `--help`. The Ascend option names matched the image source, including the factory-handled FlashComm1 flag. Static checks verified the 37 requested sizes up to 192, event endpoint and shared Engram settings. |
| Image-specific Python suite | **15 passed**. Parsed the generated command with pool on and off, verified API key redaction, decoded a real v0.35 BlockStored message, compared expert map strings and tested lookup errors, socket recovery, metrics and prompt handling. |
| Patch lifecycle | Installed the five patches twice against the embedded Git trees. Verification caught injected drift. Revert restored clean source files. A second-tree conflict left the first tree unchanged. Reinstall and verification passed. A separate fixture injected a write error after both trees changed and verified rollback. |
| Memcache | Isolated release validator accepted zero worker DRAM and rejected 8, 16 and 128 GB. The image's real MetaService started on loopback, reported zero DRAM and failed the positive-capacity check as expected. Provider lifecycle tests used doubles. |
| Checkpoint | Compared published SHA-256 records for the [90-file pin](../scripts/x0ken0-1214.sha256). Checked config, quantization description and index with 83 indexed shards, four mtpq shards, 46,080 W4A8 main expert projections and 1,152 W4A8 draft expert projections. Header tests used small fixtures. The full assembled production weights were unavailable. |

The first full Linux run exposed a timing race. A mock stream could finish during the 50 ms allowed for a stats read. The test now pauses the mock producer at both boundaries until the client observes the counters. All original accounting assertions remain. Testing also caught mutation of nested context while the stock encoder sorted tool messages. The compatibility patch copies the context before sorting.

## Limits and required checks

- The CPU harness disables NPU discovery and supplies a CPU device default and the Ascend quantization choice to the real parser. The tokenizer test uses a small byte-level vocabulary with the release's special tokens. Production token IDs, model loading, parser behavior during generation, graph capture, async scheduling and hybrid cache resolution require the real deployment.
- The image environment wrapper resolved CANN P253 and ATB ABI 1. A vendor library discovery subprocess faulted under emulation while probing for `libascend_hal.so`. The wrapper returned success, but the host driver was absent and native NPU import was unavailable. The expert-map test also exposed an emulated torch comparison fault. The final logging path copies the map once and formats a Python list. No device behavior is inferred from these emulation results.
- Before draining, run `make checkpoint` against the assembled files at the final path. Confirm the actual old pool size, memory reserve, HDK, firmware, HCCS, LingQu and vendor dispatch status. Record the sanitized site config and rollback inventory separately.
- With traffic closed, follow the [deployment sequence](offline-deployment.md#5-创建容器). The real provider, SDMA transfer, 16-die math and HCCL, complete weight load, graph grids and K=5 draft acceptance remain unverified. Check live streaming, authentication, cache deltas, near-limit input, cancellation, tool use, mixed load and recovery. The automated fixed requests cover only part of this list. A synthetic check confirmed that external hits alone cannot satisfy the backend-read requirement. No old-versus-new production vocabulary comparison or real cross-rank cache test ran here. Stop or revert on a failed gate.
