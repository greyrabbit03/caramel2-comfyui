# Source ledger

Access date for all entries: 2026-12-23 unless noted otherwise.

| Claim | Source | Location | Confidence |
| --- | --- | --- | --- |
| ComfyUI version is `0.49.3` | Local `comfyui_version.py` | line 3 | VERIFIED-IN-SOURCE |
| ComfyUI commit is `a75193d3fb7218b5bc53d8be6f2542a6cbcc5def` | Local Git checkout | `git rev-parse HEAD`, confirmed by environment probe | VERIFIED-BY-RUN |
| Frontend pin is `1.61.21` | Local `requirements.txt` | line 1 | VERIFIED-IN-SOURCE |
| Embedded Python is `3.12.10`; Torch is `2.8.0+cu128` | Environment probe | Embedded Python package/runtime queries | VERIFIED-BY-RUN |
| RTX 3060 is physical CUDA index `1`; RTX 5060 Ti is index `0` | Environment probe | `nvidia-smi` and Torch device queries | VERIFIED-BY-RUN |
| `--cuda-device 1` selects the RTX 3060 | Local Easy-Install 3060 launcher | `3060 Launchers/Start ComfyUI.bat` | VERIFIED-IN-SOURCE |
| V3 audio waveform shape is `[B, C, T]` and runtime key is `sample_rate` | Installed ComfyUI source | `comfy_api/latest/_input/basic_types.py`; `comfy_extras/nodes_lt_audio.py` | VERIFIED-IN-SOURCE |
| Native audio output/save/preview nodes exist | Installed ComfyUI source | `comfy_extras/nodes_audio.py`; `comfy_api/latest/_ui.py` | VERIFIED-IN-SOURCE |
| Caramel 2 is a 1.1B-parameter English TTS model with female/male voices and six tones | Hugging Face model card | https://huggingface.co/naklecha/caramel-2 | VERIFIED-IN-SOURCE |
| Official model files are `config.json`, `tokenizer.json`, `model.safetensors`, `vocoder.safetensors`, and `voices.safetensors` | Hugging Face model card | Model card “What's in this repo” | VERIFIED-IN-SOURCE |
| Official model and code license is Apache-2.0 with attribution requirements | Hugging Face model card and repository | Model card license section; local `LICENSE`, `NOTICE`, and `LICENSES-AND-ATTRIBUTION.md` | PARTIAL — attribution included; upstream license text not independently re-fetched |
| Upstream source revision | Official `naklecha/caramel-2` repository | Commit `f44268ee688ffb1d857c65905e0e35a5e5dd30f8`, confirmed by architecture probe | VERIFIED-IN-SOURCE |
| Hugging Face model revision | Hugging Face model repository | Revision `c9d3330b16626cbbf49339387c67386326aed792`, confirmed by architecture probe | VERIFIED-IN-SOURCE |
| Upstream inference architecture and exact tensor contracts | Official `naklecha/caramel-2` repository | `caramel.py` call chain, attention/RoPE/KV cache, flow matching, vocoder, candidate scoring, and mastering traced in source | VERIFIED-IN-SOURCE |
| Acoustic/vocoder/voice tensor counts, shapes, and dtypes | Hugging Face safetensors headers | 415 BF16 acoustic tensors; 145 FP32 vocoder tensors; 10 voice tensors | VERIFIED-IN-SOURCE |
| PyTorch parity, NVIDIA output quality, and speed | Local standalone baseline and upstream MLX comparison | `BASELINE.md`; PyTorch output verified, MLX parity not tested | PARTIAL |
| Standalone RTX 3060 baseline produced valid PCM_24 audio | Local standalone smoke run and WAV inspection | `BASELINE.md`; 61,440 frames / 1.280 s in the smoke run | VERIFIED-BY-RUN |
| V3 nodes register on installed ComfyUI | Local `/object_info` queries | `Caramel2Loader`, `Caramel2Generate`, and `Caramel2SaveWAV` returned expected schemas | VERIFIED-BY-RUN |
| API and UI workflows execute and reload | Local ComfyUI server and frontend graph loader | Current offline API output plus isolated frontend imports of all three auto-download UI JSON files; earlier frontend-queued `single_00002.wav` and `single_00004.wav` | VERIFIED-BY-RUN |
| Eager and compiled benchmark results | Local fixed-workload benchmark harness | `OPTIMIZATION_REPORT.md`; three warm runs per configuration | VERIFIED-BY-RUN |
| Compiled versus eager audio quality | Local waveform/loudness comparison | Correlation 0.99249; listening/ASR not performed | PARTIAL |
| Final unit and pytest discovery | Local embedded runtime and pytest 8+ collection plugin | 24 tests passed with each runner; auto-download detection and failure paths covered | VERIFIED-BY-RUN |
| Fresh-copy package validation | Clean temp copy without Git, weights, WAVs, caches, or benchmark artifacts | `scripts/validate_package.py` passed | VERIFIED-BY-RUN |

## Process sources

- Agent Lattice ComfyUI Engineer skill pack: `comfyui-expert`, `custom-node-engineering`, `node-api-v3`, `standalone-inference`, `model-integration`, `comfyui-workflow-architecture`, `workflow-visual-design`, `workflow-subgraphs`, `performance-profiling`, and `comfyui-optimization-master`.
- The skill pack's ComfyUI `0.46.0` snapshot is process guidance only. This project's installed `0.49.3` source is authoritative for API claims.
