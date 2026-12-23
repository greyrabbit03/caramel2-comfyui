# Integration plan

**Status:** design gate; implementation and runtime validation are separate gates.
**Baseline:** `BASELINE.md` (PASS, real RTX 3060 WAV artifact).

## Node graph

```text
Caramel2Loader ── CARAMEL2_MODEL ──> Caramel2Generate ── AUDIO ──> PreviewAudio
                                      │                         SaveAudioAdvanced
                                      └──────────────────────> Caramel2SaveWAV
```

The loader is separate from generation so ComfyUI can cache the loaded engine across prompts with unchanged loader inputs. Generation returns native audio; the WAV node is an output sink, and native ComfyUI audio nodes provide preview and compressed formats.

## Type contracts

| Node / socket | ComfyUI type | Runtime value |
| --- | --- | --- |
| Loader `device` | `COMBO` | `cuda` uses `comfy.model_management.get_torch_device()`; `cpu` uses CPU |
| Loader `compile_flow` | `BOOLEAN` | Opt-in TorchInductor flow compilation; default false |
| Loader `auto_download` | `BOOLEAN` | Optional; default true. Fetches only missing/empty files into `models/caramel2`; false requires manual setup |
| Loader output `model` | `CARAMEL2_MODEL` | Loaded `CaramelEngine` instance; no model load at import time |
| Generate `model` | `CARAMEL2_MODEL` | Engine instance produced by loader |
| Generate `text` | `STRING` | English text; pause tags `<p:200>`, `<p:500>`, `<p:900>` supported |
| Generate `voice` | `COMBO` | `caramel-2-female` or `caramel-2-male` |
| Generate `tone` | `COMBO` | `normal`, `thinking`, `happy`, `excited`, `serious`, `shout` |
| Generate `schedule` | `COMBO` | `cosine125_180`, `cosine130_185`, `linear120_185`, `flat125` |
| Generate `seed` | `INT` | Fixed integer seed; candidate k uses seed + k |
| Generate `steps` | `INT` | Flow steps, minimum 2; upstream default 16 |
| Generate `best_of` | `INT` | 1–4 candidates |
| Generate `master` | `BOOLEAN` | Apply reference loudness mastering when true |
| Generate `codec_condition` | `BOOLEAN` | Apply optional Opus voice conditioning when mastering |
| Generate output `audio` | `AUDIO` | `waveform` float32 CPU `[1, 1, T]`, `sample_rate = 48000` |
| Save WAV `audio` | `AUDIO` | Same native audio contract |
| Save WAV `filename_prefix` | `STRING` | Contained beneath ComfyUI output directory |
| Save WAV UI | `audio` UI payload | Saved PCM_24 WAV result metadata |

## Model and device policy

- All five weights resolve only beneath ComfyUI `models/caramel2`; automatic downloads use that same destination and the pinned upstream revision.
- Existing nonempty files are kept. `auto_download=false` provides an offline/manual path with actionable missing-file errors.
- `cuda` means ComfyUI's selected device, not a hard-coded physical index. Use the Easy-Install `3060 Launchers` for RTX 3060; the root `all` launcher is not a valid benchmark configuration.
- No import-time loads, downloads, global model registry, or ComfyUI core edits.
- Engine inference context is owned by ComfyUI. The standalone smoke script owns its own context.

## Workflow organization

Use left-to-right stages with labeled semantic groups:

1. **Setup / model** — loader and device note.
2. **Text / voice** — generation controls and prompt note.
3. **Inference** — generate node and sampling note.
4. **Output** — native preview, compressed save, and PCM WAV save.

Each UI workflow includes a `MarkdownNote` node with concise usage and prompting instructions. API JSON companions are provided for deterministic execution and benchmarking. Native subgraphs will only be added after a save/reload round-trip is verified on frontend `1.61.21`; labeled groups are the fallback, not a claim of subgraph support.

## Validation gates

- Schema validation and `/object_info/<node_id>` registration proof.
- Clean import with only this pack whitelisted.
- Saved UI workflow reload and re-execution producing inspected audio.
- Baseline vs node parity on fixed input/seed/settings.
- At least three warm benchmark runs per configuration with median/range, peak VRAM, and output quality comparison.
