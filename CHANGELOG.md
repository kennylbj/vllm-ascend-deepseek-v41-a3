# Changelog

## Unreleased

- Keep bounded Fused MC2 on for A3 Docker and set the production memory budget to 0.88. Existing private configurations take precedence.
- Wait for readiness on start and restart. `make stop` now drains and stops the entire instance, including its watchdog and KV pool. Global worker cleanup has been removed.
- Consolidate benchmarks and move private runtime helpers to `scripts/lib` and diagnostics to `scripts/tools`. See the [operations guide](docs/operations.md) for migration and rollback.

Earlier release notes are available in Git history.
