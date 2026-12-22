# Phase checklist

- [x] **FRAME** — Objective, constraints, and success criteria recorded in `TASK.md`.
- [x] **ENVIRONMENT** — Python, PyTorch, CUDA, driver, GPU/VRAM, ComfyUI version/commit, and frontend pin captured.
- [x] **RESEARCH** — Official model and ComfyUI sources recorded in `SOURCE_LEDGER.md` with confidence labels.
- [x] **CODE_AUDIT** — Upstream inference call chain traced in source.
- [x] **INVENTORY** — Required local weights verified by runtime loading and safetensors header/size checks.
- [x] **BASELINE** — Standalone RTX 3060 inference produced and inspected valid WAV artifacts; refactor rerun passed.
- [x] **DESIGN** — Node/type contracts and integration plan recorded; V3 implementation completed.
- [x] **IMPLEMENT** — V3 nodes import and register without import-time loads/downloads.
- [x] **FUNCTIONAL** — Minimal ComfyUI workflow produces valid audio with expected shape/range/sample rate.
- [x] **WORKFLOW_VAL** — Workflows save, reload, and re-execute; examples and Markdown notes shipped.
- [x] **PROFILING** — Load/cold/warm latency, throughput, peak VRAM/RAM, and quality recorded.
- [x] **OPTIMIZATION** — One-variable experiments measured against baseline; failures and rollback retained.
- [x] **DOCS** — README, model placement, examples, limitations, and licenses written.
- [x] **RELEASE** — Final unittest/pytest/validator/fresh-copy and Git checks pass; local commit prepared.

## Remaining verification

- Listening and ASR intelligibility comparison.
- Numerical parity with upstream MLX.
- CPU end-to-end inference.
- Native subgraph save/reload round-trip.
- Clean-install test in a second ComfyUI environment.
- Other GPUs, drivers, ComfyUI versions, and frontend versions.
- GitHub Actions execution; no push or publish has been performed.

## Repository state

- Git repository initialized locally; no remote, publish, or push has been performed.
