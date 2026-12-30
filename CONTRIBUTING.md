# Contributing

Keep secrets, weights, local configuration and runtime output out of Git.
Run `make lint`, `make test` and `make image-test` before release. The image test uses
the local ARM64 image without network access, credentials or NPU devices.

Keep [patch series](scripts/patches/vllm-ascend-v0.35.0rc1/README.md) in upstream path
order. Update the manifest and test installation, verification and rollback together.
For performance changes compare the same workload on an isolated A3 node.
Use `make bench`, `make bench WORKLOAD=8k` or `make bench WORKLOAD=multi`.

Contributions are licensed under Apache-2.0.
