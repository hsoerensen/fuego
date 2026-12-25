## Summary

Describe what changed and why.

## Checks

- [ ] Public GitHub Actions CI (`Registry, Protocol & Harness Checks`) is green
- [ ] No secrets, personal hostnames, or private LAN/tailnet IPs added

## DGX Spark Proof (Required for Rust / CUDA / Server PRs)

Before maintainer confirmation on the primary cluster, run `./scripts/ci_spark.sh --url http://127.0.0.1:18080` against a clean commit on your DGX Spark and paste the generated proof block below (add `--sparkmodelbench` when changing kernels, serving paths, or sampling):

```text
<!-- Paste the "COPY-PASTE SPARK CI PROOF FOR PR" output from ./scripts/ci_spark.sh here -->
```
