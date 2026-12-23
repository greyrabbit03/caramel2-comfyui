# Caramel 2 workflows

These examples use the V3 nodes `Caramel2Loader`, `Caramel2Generate`, and `Caramel2SaveWAV`, plus ComfyUI's native `PreviewAudio` node.

## Import and run

1. Install this repository as a custom-node directory and restart ComfyUI.
2. Leave `auto_download=true` on `Caramel2Loader`. On the first run, the loader checks `ComfyUI/models/caramel2` and downloads only missing or empty files. The large acoustic checkpoint makes the first run slower.
3. For offline/manual setup, set `auto_download=false` and place `config.json`, `tokenizer.json`, `model.safetensors`, `vocoder.safetensors`, and `voices.safetensors` in ComfyUI's `models/caramel2` directory.
4. Launch ComfyUI with the Easy-Install **3060** launcher for RTX 3060 testing. The loader's `cuda` option uses ComfyUI's selected device; do not use the root `all`-GPU launcher for these benchmarks.
5. Open a UI workflow JSON in ComfyUI, inspect the labeled groups and `MarkdownNote` node, then queue the workflow.
6. Use the API JSON companion for deterministic HTTP execution or benchmarking.

## Examples

| Workflow | Purpose | Suggested settings |
| --- | --- | --- |
| `01-single-voice.json` | Load once, synthesize one English line, preview and save PCM WAV | 16 steps, 1 candidate for a quick first run; try 4 for upstream-style candidate selection |
| `02-dialogue.json` | Reuse one loader for female and male lines | Separate short lines; use different seeds and inspect each output |
| `03-fast-benchmark.json` | Fixed single-candidate workload for repeatable latency/VRAM measurements | 10 steps, 1 candidate, fixed seed; opt-in flow compilation enabled; keep mastering settings explicit |

## Loader options

`auto_download` is enabled by default and is optional in API prompts, so older prompts without it retain the automatic behavior. It downloads only missing or empty files from the pinned `naklecha/caramel-2` revision; existing nonempty files are not overwritten. Set it to `false` for a fully offline workflow. `compile_flow` is disabled by default to preserve the eager inference path. Enable it only when you accept a long first-run compilation and small numerical differences. On the measured RTX 3060 workload, the first compiled run took about 58 s, while three warm runs had a 3.98 s median versus 8.81 s for eager mode. Listening/ASR quality remains unverified; waveform correlation was 0.9925 and loudness was nearly unchanged.

## Canvas organization

- Flow runs left to right: **Setup → Prompt / inference → Output**.
- The first execution node is 80 px below each group origin so the colored group title remains visible above it.
- Groups are labeled and color-coded; color is never the only indicator.
- Each UI workflow contains a `MarkdownNote` node with usage, prompting instructions, and limitations.
- API JSON files contain execution nodes only; notes and groups are frontend-only.
- Native subgraphs are intentionally omitted until a save/reload round-trip is verified on the installed frontend. Groups provide the reusable visual organization without claiming unverified subgraph serialization.

## Prompting guidance

Each `MarkdownNote` includes workflow-specific steps and the upstream Caramel 2 prompting rules: use short English lines, write numbers as words, type hesitations naturally, and treat `<p:200>`, `<p:500>`, and `<p:900>` as pause hints rather than timers. Try another seed when a line sounds wrong, and listen carefully to numbers and letters.

Sources: [Hugging Face model card](https://huggingface.co/naklecha/caramel-2) and [upstream repository](https://github.com/naklecha/caramel-2).

## Quality and safety notes

- Caramel 2 is English-only. Short lines generally produce more reliable speech than long replies.
- Pause tags are hints, not sample-accurate timers. Numbers and letters should be listened to carefully.
- `best_of=1` avoids candidate ranking and is the fastest starting point. Higher candidate counts can improve selection but increase latency and memory.
- Mastering uses `pyloudnorm`; optional Opus conditioning uses `ffmpeg` when available. Disable either only when you intentionally want the corresponding quality/speed trade-off.
- Generated WAV files are written beneath ComfyUI's output directory. Raw benchmark artifacts and model weights are excluded from Git.
