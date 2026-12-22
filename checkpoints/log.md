# Checkpoint log

## 2026-12-23 — Baseline gate passed and integration scaffold
- Standalone RTX 3060 inference passed with valid PCM_24 WAV artifacts; all 8 baseline unit tests passed.
- Refactored engine to expose `synthesize` without inference-mode wrappers; standalone WAV wrapper and smoke script own the inference context.
- Reran real smoke inference after refactor: valid 48 kHz mono audio, 61,440 frames, finite range, peak CUDA allocated 2,498,889,728 bytes.
- Added `INTEGRATION_PLAN.md`, `benchmark_standalone.py`, and `workflows/README.md` for grouped single-voice, dialogue, and fast-benchmark workflows.
- Added repository validator, GitHub Actions workflow, license/attribution, contributor/security/conduct docs, and SVG branding.
- Raw benchmark outputs are ignored by Git; model weights remain outside the repository.
- V3 node implementation workstream is running. Next: review nodes, register them in ComfyUI, generate/test workflows, then benchmark and optimize.

## 2026-12-23 — Release candidate validated
- V3 nodes, real RTX 3060 inference, API/UI workflows, SVG branding, documentation, and measured flow-compilation optimization are complete.
- Final validation: 21 unittest tests and 21 pytest tests passed; package validation and a fresh-copy run passed.
- Added pytest 8+ collection compatibility without changing the ComfyUI entrypoint; unittest remains available without a test dependency.
- Git repository initialized locally. Model weights, WAVs, caches, runtime logs, and benchmark artifacts are excluded; no remote, publish, or push was performed.
- Remaining unverified: listening/ASR quality, MLX numerical parity, CPU inference, native subgraph round-trip, a second clean ComfyUI installation, other hardware/software combinations, and GitHub Actions execution.
