# Security

## Reporting

If you find a vulnerability in this deployment tooling, please **do not open a
public issue**. Contact the maintainers privately with:

- affected script/version,
- reproduction steps,
- impact assessment.

For vulnerabilities in vLLM, vLLM Ascend, CANN or the model itself, report to
the respective upstream projects.

## Deployment model

This project assumes a **trusted operator on a dedicated inference node**. It
provides no tenant isolation, no request accounting and no rate limiting.

## API access

- Set `DSV41_API_KEY` to a long random value (for example `openssl rand -hex 32`).
  With an empty key the server
  accepts unauthenticated requests; `serve.sh` prints a warning but does not
  block startup for loopback-only testing.
- The server speaks plain HTTP and bearer tokens are sent in clear text.
  Use it only on trusted links and trusted networks.
- Keep keys out of command arguments, shell history, committed config and logs.
  Create files with `umask 077` before entering secrets. The launcher checks
  `config/dsv41.env` and `config/dsv41.local.env` before sourcing them and
  checks `/etc/dsv41.env` on the host during systemd invocation. Use regular
  files owned by the service user with mode `0600` or `0400`. Symlinks are rejected.
  Correct permissions on existing files and rotate any key exposed previously.
- Restrict supervisor, rank and router management endpoints to trusted hosts.
  `/router/ready` can return 200 while drained. Use `/health` for admission.

## Resource exhaustion

The service has fixed limits (`--max-num-seqs`, `--max-model-len`,
`--max-num-batched-tokens`). A client can still occupy all slots for a long
time with large generations. Add quota/rate limiting when the endpoint is
shared.

## Process and filesystem privileges

Scripts run as root to access NPU devices and the rootfs. Consequences:

- Keep `DSV41_CLEAN_ALL_VLLM=0` for instance-scoped cleanup. Setting it to 1
  also targets unrelated VLLM workers on the node.
- Config files are sourced as shell. Only edit files you trust; do not point
  `DSV41_PROJECT_ROOT/config` at world-writable locations.
- The rootfs is extracted from a remote registry. Layer content is verified
  against the manifest's SHA-256 digests, but you must trust the registry and
  the pinned image reference.

## Prompt and output data

vLLM logs metadata by default. Avoid enabling verbose request logging on
production nodes handling sensitive prompts. `/metrics` exposes counters, not
request content.
