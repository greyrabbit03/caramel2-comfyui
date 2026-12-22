# Research: Caramel 2 inference

**Sources accessed:** 2026-12-23
**Official repository:** https://github.com/naklecha/caramel-2
**Code commit:** `f44268ee688ffb1d857c65905e0e35a5e5dd30f8`
**Model repository:** https://huggingface.co/naklecha/caramel-2
**Model revision:** `c9d3330b16626cbbf49339387c67386326aed792`

## Status

- `VERIFIED-IN-SOURCE`: upstream `caramel.py` and `requirements.txt` were read directly.
- `VERIFIED-IN-SOURCE`: local `models/caramel2/config.json` was read directly.
- `NOT VERIFIED`: NVIDIA/PyTorch end-to-end output quality and performance.
- `UNKNOWN`: final weight integrity until all five downloads complete and are inspected.

## Official inference call chain

1. `CaramelEngine.__init__` loads JSON config, tokenizer, voice conditioning, acoustic model, and vocoder.
2. `CaramelAcousticModel.load_checkpoint` renames `feat_decoder.estimator.` keys and fuses separate Q/K/V and gate/up projections into QKV and gate/up projections.
3. `CaramelTokenizer.encode` normalizes whitespace, preserves `<p:200>`, `<p:500>`, and `<p:900>` as pause tokens, and adds BOS plus audio-start IDs in prefix preparation.
4. `_prepare_prefix` prefills base and residual transformer stacks with voice KV caches.
5. `_patches` / `_patches_batch` generate acoustic patches autoregressively. Each patch uses flow matching with classifier-free-style guidance and an autoregressive stop head.
6. `CaramelVocoder.decode` applies causal convolutions, Snake activations, transposed-convolution upsampling, and residual dilated convolutions to produce 48 kHz mono audio.
7. `generate` optionally produces multiple candidates, ranks them with `_score_candidates`, masters the selected waveform with `_master_audio`, and writes PCM WAV.

## Architecture from local config

- Backbone: 14 layers, hidden size 2048, 16 heads, 2 KV heads, head dimension 128.
- Residual backbone: 4 layers.
- Patch encoder: 12 layers, hidden size 1024.
- Flow estimator: 12 layers, hidden size 1024.
- Acoustic patch: 4 × 64 features.
- FSQ bottleneck: 512 dimensions, scale 9.
- Maximum input/prefix configuration: 8192 positions.
- Vocoder upsampling rates: `[8, 6, 5, 2, 2, 2]`; product is 2880 latent-step scaling before patch/rate details are applied.
- Sample rate: 48,000 Hz.

## Upstream defaults and controls

- Voices: `caramel-2-female`, `caramel-2-male`.
- Tones: `normal`, `thinking`, `happy`, `excited`, `serious`, `shout`.
- Schedules: `cosine125_180` (default), `cosine130_185`, `linear120_185`, `flat125`.
- Default flow steps: 16; official CLI says 10 is faster.
- Default candidates: 4; `best_of=1` avoids candidate ranking and is about twice as fast on Apple Silicon.
- Default seed: 697.
- Output: mono 48 kHz PCM WAV, mastered toward -16 LUFS with peak limiting.

## Port constraints

- Upstream uses MLX and Apple Silicon-specific fast attention/compilation. It cannot be executed unchanged on this Windows NVIDIA target.
- A local PyTorch port is required for the standalone baseline and node integration.
- Preserve checkpoint key mapping, RoPE, KV-cache semantics, dtype, flow guidance, vocoder padding, and output mastering.
- Do not claim parity until real audio artifacts and fixed-seed comparisons are inspected.
- Keep dependencies minimal and compatible with the existing embedded Torch stack; do not install MLX or change Torch globally.
