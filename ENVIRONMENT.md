# Environment

**Probe date:** 2026-12-23
**Status:** VERIFIED-BY-RUN (read-only environment inspection)

## Software

| Component | Value |
| --- | --- |
| OS | Windows 11/10 64-bit (win32 harness) |
| ComfyUI | `0.49.3`, tag `v0.49.3` |
| ComfyUI commit | `a75193d3fb7218b5bc53d8be6f2542a6cbcc5def` |
| Frontend package | `comfyui-frontend-package==1.61.21` |
| Python | Embedded Python `3.12.10`, 64-bit |
| PyTorch | `2.8.0+cu128` |
| Torch CUDA runtime | `12.8` |
| Driver | `621.47` |
| Torch stack | `torch`, `torchvision`, and `torchaudio` are matched `2.8.0/0.23.0/2.8.0+cu128` builds |
| Relevant I/O packages | `safetensors 0.8.0`, `av 18.0.0`, `numpy 2.5.5`, `scipy 1.17.1` |

Use the installation's embedded Python from the Easy-Install root. Do not mix system Python or upgrade individual Torch components.

## GPUs

| CUDA index before filtering | GPU | Memory |
| --- | --- | --- |
| `0` | NVIDIA GeForce RTX 5060 Ti | 16,311 MiB |
| `1` | NVIDIA GeForce RTX 3060 | 12,288 MiB |

**Target:** RTX 3060 only. The Easy-Install launcher under `3060 Launchers` passes `--cuda-device 1`. Inside that filtered ComfyUI process, the RTX 3060 is the only visible CUDA device and appears as `cuda:0`.

The root launcher uses `--cuda-device all` and must not be used for these tests.

## Runtime state at probe

- No ComfyUI embedded-Python process was running.
- No listener was present on ports `8188`, `8189`, or `8190`.
- No active `extra_model_paths.yaml` was present.
- Default model root: ComfyUI's `models` directory.
- Requested Caramel 2 model directory: `models/caramel2` beneath that root.

## Test controls

- Use the embedded Python and the RTX 3060 launcher.
- Record the exact launch flags and cache mode for every benchmark.
- Disable other GPU workloads during timed runs.
- Keep cold and warm runs separate; use at least three warm repetitions and report medians and ranges.
