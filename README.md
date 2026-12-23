# Caramel 2 for ComfyUI

![Caramel 2 local text-to-speech for ComfyUI](assets/banner.svg)

Local ComfyUI V3 nodes for [naklecha/caramel-2](https://huggingface.co/naklecha/caramel-2), a 1.1B-parameter English text-to-speech model. This package includes a PyTorch inference port, model loading, native ComfyUI audio output, PCM WAV saving, organized workflows, tests, and measured RTX 3060 benchmarks.

> **Status:** real inference and ComfyUI workflow execution are **VERIFIED** on the local RTX 3060. Opt-in flow compilation is **OPTIMIZED (measured)**. Listening/ASR quality and numerical parity with the upstream MLX implementation are **NOT VERIFIED**.

## Features

- `Caramel2Loader`: detects the five files in ComfyUI's `models/caramel2` directory and, by default, downloads only missing or empty files when the loader runs. No import-time downloads.
- `Caramel2Generate`: native `AUDIO` output at 48 kHz, mono float32 `[1, 1, T]`.
- `Caramel2SaveWAV`: safe PCM_24 WAV output beneath ComfyUI's output directory.
- Female/male voices, six tones, four guidance schedules, pause tags, seeds, flow steps, and 1–4 candidates.
- Optional `compile_flow` TorchInductor path with a measured warm-speed improvement.
- Three UI workflows with labeled groups and in-canvas notes, plus API JSON companions.
- Original SVG banner and icon, Apache-2.0 license, and upstream attribution.

## Tested environment

| Component | Tested value |
| --- | --- |
| ComfyUI | `0.49.3`, commit `a75193d3fb7218b5bc53d8be6f2542a6cbcc5def` |
| Frontend | `comfyui-frontend-package==1.61.21` |
| Python | Embedded `3.12.10` |
| PyTorch | `2.8.0+cu128` |
| GPU | NVIDIA GeForce RTX 3060, 12,288 MiB, compute capability 8.6 |
| Driver | `621.47` |

Other combinations are **NOT VERIFIED**. See `COMPATIBILITY`.

## Installation

1. Copy this repository folder to `ComfyUI/custom_nodes/ComfyUI-Caramel2`.
2. Use ComfyUI's embedded Python environment. Install missing Python dependencies from `requirements.txt` if needed; do not replace or upgrade its matched Torch build. The auto-download path uses `huggingface_hub`.
3. Restart ComfyUI. The nodes appear under **audio / caramel2**.
4. Open a workflow and leave `auto_download=true` (the default). On the first loader execution, missing or empty files are downloaded from the [Caramel 2 model repository](https://huggingface.co/naklecha/caramel-2/tree/main) into `ComfyUI/models/caramel2`. The first run may take a while because `model.safetensors` is about 2.2 GB.
5. For RTX 3060 testing, use the Easy-Install **3060 launcher** supplied with your installation. The loader's `cuda` option uses ComfyUI's selected device; it does not choose a physical GPU index itself.

For offline or manual setup, set `auto_download=false` and place these five files in `ComfyUI/models/caramel2`:

- `config.json`
- `tokenizer.json`
- `model.safetensors`
- `vocoder.safetensors`
- `voices.safetensors`

No network requests occur at import time. A complete local model set performs no downloads. Model weights and generated audio are not included in Git.

## Nodes

### Caramel2 Loader

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `device` | `COMBO` | `cuda` | `cuda` uses ComfyUI's selected device; `cpu` uses CPU. CPU inference is not tested in this package. |
| `compile_flow` | `BOOLEAN` | `false` | Opt-in TorchInductor flow compilation. First run is slower; numerical output may differ. |
| `auto_download` | `BOOLEAN` | `true` | Detect missing or empty files and download them from the pinned upstream revision into `models/caramel2`. Disable for offline/manual setup; existing nonempty files are kept. |

Output: `model` — `CARAMEL2_MODEL`, a loaded `CaramelEngine` instance. The loader constructs the engine only when executed. If a download fails, the error identifies the file and suggests checking the connection or using manual mode.

### Caramel2 Generate

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `model` | `CARAMEL2_MODEL` | required link | Engine from the loader. |
| `text` | `STRING` | empty | English text. `<p:200>`, `<p:500>`, and `<p:900>` are pause hints. |
| `voice` | `COMBO` | `caramel-2-female` | Female or male voice. |
| `tone` | `COMBO` | `normal` | `normal`, `thinking`, `happy`, `excited`, `serious`, or `shout`. |
| `schedule` | `COMBO` | `cosine125_180` | Guidance schedule. |
| `seed` | `INT` | `697` | Base seed; candidate *k* uses seed + *k*. |
| `steps` | `INT` | `16` | Flow steps, minimum 2. |
| `best_of` | `INT` | `4` | Candidates from 1 to 4. Use 1 for the fastest starting point. |
| `master` | `BOOLEAN` | `true` | Apply loudness normalization and peak limiting. |
| `codec_condition` | `BOOLEAN` | `true` | Apply optional Opus voice conditioning when mastering; requires `ffmpeg` when available. |

Output: `audio` — native ComfyUI `AUDIO` with `waveform` float32 CPU `[1, 1, T]` and `sample_rate = 48000`.

### Caramel2 Save WAV

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `audio` | `AUDIO` | required link | Native ComfyUI audio. |
| `filename_prefix` | `STRING` | `audio/Caramel2` | Output prefix; traversal and symlink escapes are rejected. |

This is an output node. It writes PCM_24 WAV files beneath ComfyUI's output directory and returns saved-audio UI metadata.

## Workflows

Open `workflows/01-single-voice.json`, `workflows/02-dialogue.json`, or `workflows/03-fast-benchmark.json` in ComfyUI. Each has labeled setup, inference, and output groups plus a `MarkdownNote` node with usage and prompting instructions. API companions are named `*.api.json`.

- **Single voice:** load once, synthesize, preview, and save WAV.
- **Dialogue:** reuse one loader for female and male lines.
- **Fast benchmark:** fixed single-candidate workload with opt-in flow compilation enabled.

Native subgraphs are intentionally not claimed: their save/reload serialization was not verified on this frontend. The labeled groups are verified and reload correctly.

See `workflows/README.md` for operating notes and `workflow-previews/` for high-resolution ComfyUI layout exports.

## Benchmark summary

Fixed text, seed `697`, one candidate, 16 flow steps, one warm-up, and three warm runs on the RTX 3060:

| Path | Warm median | Peak allocated | Result |
| --- | ---: | ---: | --- |
| Eager baseline | 8.814 s | 2467.9 MiB | Baseline |
| Opt-in flow compilation | **3.978 s** | **2467.9 MiB** | **2.216× speedup; opt-in** |

The first compiled run took 58.351 s. Compiled and eager outputs had the same frame count and very similar waveform/loudness metrics (correlation 0.99249), but their hashes differ and listening/ASR quality remains unverified. Native GQA and direct device loading were measured and rejected. See `OPTIMIZATION_REPORT.md` for all rows, ranges, memory, quality metrics, and rollback instructions.

## Validation status

- **VERIFIED:** 24 local unit tests, including complete/partial/empty model detection and mocked download failures; clean ComfyUI import; `/object_info` registration; API workflows; an isolated offline RTX 3060 workflow with the updated loader; a real pinned `config.json` download; current MarkdownNote UI imports, refreshed layout previews, and valid PCM_24 audio.
- **PARTIAL:** compiled-output waveform/loudness similarity; optional no-Opus latency improvement.
- **NOT VERIFIED:** listening/ASR intelligibility, MLX numerical parity, CPU inference, streaming playback, native subgraph round-trip, full-checkpoint network download/recovery, and other hardware/software combinations.

Run local checks with:

```bash
python -m unittest discover -s tests -v
python scripts/validate_package.py
```

ComfyUI-specific tests are skipped when the ComfyUI runtime is unavailable. Install `requirements.txt` before running the checks, and `requirements-dev.txt` if you use pytest. CI runs `python -m pytest tests -q` with pytest 8 or newer; the unittest command above needs no additional test dependency. The local integration report is in `TEST_REPORT.md`.

## Limitations

- Caramel 2 is English-only. Short lines are more reliable than long replies; numbers and letters need careful listening.
- Pause tags are hints, not sample-accurate timers.
- The upstream implementation targets MLX/Apple Silicon. This is a new PyTorch/NVIDIA port, not an upstream-tested backend.
- `compile_flow` is disabled by default because compilation is expensive on the first run and changes numerical output slightly.
- No streaming node is exposed. Candidate ranking and optional Opus conditioning add host-side work.
- Model weights are stored separately in `models/caramel2` and are not included in Git. Automatic download requires network access and `huggingface_hub`; disable it for offline use.

## License and attribution

Project code and original assets are Apache-2.0; see `LICENSE`. Caramel 2 weights and upstream inference code are Copyright 2026 Cloudy Softwares Inc. and are Apache-2.0; see `NOTICE` and `LICENSES-AND-ATTRIBUTION.md`. The PyTorch adaptation is a modification and is not endorsed by Cloudy. Distilled from VoxCPM2 by OpenBMB (Apache-2.0).
