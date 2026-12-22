# Optimization report

**Date:** 2026-12-23
**Hardware:** one visible NVIDIA GeForce RTX 3060, 12,288 MiB, compute capability 8.6
**Software:** ComfyUI `0.49.3`; embedded Python `3.12.10`; PyTorch `2.8.0+cu128`; CUDA `12.8`
**Status:** `OPTIMIZED (measured)` for opt-in flow compilation; other rows are rejected or informational.

## Fixed workload and protocol

- Text: `Hello from Caramel 2. This is a fixed benchmark line.`
- Voice/tone/schedule: `caramel-2-female` / `normal` / `cosine125_180`.
- Seed `697`; `best_of=1`; mastering and Opus conditioning enabled unless a row says otherwise.
- One warm-up discarded, then three measured runs per configuration.
- Median and range are reported; no cold/warm averaging.
- Raw reports and WAVs are local ignored artifacts under `benchmark-results/bench/`.
- Every configuration produced finite, nonempty 48 kHz mono PCM_24 audio. Hashes were identical within each repeated configuration.
- Listening and ASR intelligibility were not verified. Waveform/loudness comparisons are reported where available.

## Results

| Configuration | Warm median (s) | Range (s) | Peak allocated (MiB) | Peak reserved (MiB) | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| Eager baseline | 8.814 | 8.488–8.833 | 2467.9 | 2634.0 | Baseline retained |
| Native GQA SDPA | 11.556 | 11.222–11.655 | 2476.4 | 2634.0 | **Rejected:** slower and changed duration/hash |
| Opus conditioning disabled | 8.105 | 7.804–8.192 | 2467.9 | 2634.0 | Optional ~8% latency reduction; audio post-processing differs |
| Raw audio, no mastering/codec | 8.593 | 8.460–8.661 | 2467.9 | 2634.0 | Not a consistent win; informational only |
| Direct checkpoint device load | 9.715 | 9.546–9.951 | 2462.9 | 3652.0 | **Rejected:** slower and much higher reserved memory |
| Opt-in `torch.compile` flow step | **3.978** | **3.628–4.086** | **2467.9** | **2634.0** | **Kept as opt-in** |

## Accepted experiment: flow compilation

- Change: compile the repeated flow-estimator/guidance step with `torch.compile(..., dynamic=False)`; no model weights, sampler math, or ComfyUI core changes.
- First compiled run: **58.351 s**, including compilation.
- Model load: **11.356 s**.
- Warm median: **3.978 s**, versus eager **8.814 s**.
- Speedup: **2.216×**; time reduction: **54.87%**.
- Peak allocated/reserved memory was unchanged from the eager baseline in this run.
- Three warm runs completed without OOM; hashes were identical within the compiled configuration.
- Output had the same 199,680 frames as the fixed eager run, but a different hash due to numerical/kernel differences.

### Quality comparison

| Metric | Eager | Compiled |
| --- | ---: | ---: |
| Frames | 199,680 | 199,680 |
| Waveform correlation | — | 0.99249 |
| RMSE vs eager | — | 0.01883 |
| Integrated loudness | -16.197 LUFS | -16.207 LUFS |

**Quality status:** `PARTIAL`. The outputs are valid and very similar by waveform/loudness metrics, but listening and ASR checks remain `NOT VERIFIED`. Keep compilation opt-in until a listening/ASR quality gate is completed.

## Rejected experiment details

### Native GQA

PyTorch supported `enable_gqa=True`, but the measured path was slower and produced 108 patches instead of the baseline's 104 for the fixed input. It was reverted to explicit K/V repetition.

### Direct checkpoint device load

The first attempts exposed Safetensors device-string requirements (`cuda:0` as a string). After correcting those, inference produced the same audio hash, but warm latency and reserved memory regressed. The experiment was reverted.

## Rollback

- Default `compile_flow=False` restores the eager path.
- To remove the optional compilation code, revert the `compile_flow` constructor argument, `_get_flow_step`, and its two call sites in `caramel2_baseline/engine.py`, plus the loader option in `nodes.py`.
- No model files or ComfyUI core files were changed.

## Reproduction

```powershell
$env:CUDA_VISIBLE_DEVICES='1'
<embedded-python> benchmark_standalone.py --model-dir '<model-dir>' --output-dir 'benchmark-results/bench/baseline' --text 'Hello from Caramel 2. This is a fixed benchmark line.' --steps 16 --best-of 1 --runs 3 --warmup 1
<embedded-python> benchmark_standalone.py --model-dir '<model-dir>' --output-dir 'benchmark-results/bench/compile-flow' --text 'Hello from Caramel 2. This is a fixed benchmark line.' --steps 16 --best-of 1 --runs 3 --warmup 1 --compile-flow
```

The node equivalent is the loader's `compile_flow` boolean. The `03-fast-benchmark` workflow enables it and uses 10 flow steps; its first run includes compilation.
