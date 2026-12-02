# Contributing to VITA

Thank you for your interest in contributing to **VITA**!

## Reporting Issues & Submitting Pull Requests

1. **Reproducibility First:** Bug fixes, benchmarks, and new experiments should include exact reproduction commands and honest reporting of both improvements and failure modes.
2. **Keep Repository Clean:** Never commit large pretrained weights (`.pt`, `.pth`, `.safetensors`, `.vita_db`, `.parquet`), Rust `target/` build artifacts, virtual environments, or machine-specific absolute paths.
3. **Run Verification Checks:** Before opening a PR, verify that modified Python scripts run cleanly from the repository root and Rust crates compile cleanly with `cargo check`.

---

## Contributor License Agreement (CLA)

Because VITA is dual-licensed under **GNU AGPLv3** ([`LICENSE`](LICENSE)) and a **Commercial License** ([`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md)), all contributions merged into the upstream repository require a Contributor License Agreement:

> By submitting a pull request, patch, or other contribution to this repository, you certify that you have the legal right to submit the contribution and you grant **Francis Renzaho** a perpetual, worldwide, non-exclusive, royalty-free, irrevocable copyright and patent license to reproduce, prepare derivative works of, publicly display, publicly perform, sublicense, and distribute your contribution under **both** the GNU AGPLv3 open-source license (including the Open-Research & Humanitarian Pledge in `NOTICE`) and alternative commercial license agreements.

You retain full copyright ownership of your own contributions. If you prefer not to grant dual-licensing rights, you are always welcome to maintain an independent fork under the terms of GNU AGPLv3.
