# Caramel 2 standalone PyTorch baseline

**Status: PASS — real standalone inference produced and inspected a valid WAV.**
**Scope:** baseline gate only; ComfyUI node classes are intentionally not implemented here.
**Date:** 2026-12-23

## What was run

The standalone engine loaded all five local model files, strictly loaded the acoustic checkpoint, generated an autoregressive acoustic sequence, decoded it with the neural vocoder, applied the reference mastering path, and wrote a PCM WAV. The run used the embedded Python 3.12.10 / PyTorch 2.8.0+cu128 environment and only the RTX 3060 (CUDA compute capability 8.6, 12,287.5 MiB), with one visible CUDA device.

This is a **two-flow-step, one-candidate smoke run**, not a default-quality or performance benchmark. PyTorch RNG and attention kernels are not claimed to be bit-identical to the reference MLX implementation.

## Files created

- `caramel2_baseline/model.py` — tokenizer-independent acoustic modules, RoPE, attention/KV caches, patch encoder, flow estimator, checkpoint rename/fusion, and strict loading.
- `caramel2_baseline/vocoder.py` — channels-last MLX convolution conversion, Snake activations, causal state, transposed convolutions, and residual vocoder blocks.
- `caramel2_baseline/audio.py` — guidance schedules, candidate scoring, high-pass/presence conditioning, optional Opus conditioning, LUFS normalization, and peak limiting.
- `caramel2_baseline/engine.py` — tokenizer/pause tokens, voice-prefix prefill, autoregressive stop, batched flow guidance, candidate decoding/selection, streaming, and WAV generation.
- `caramel2_baseline/__init__.py` — reusable public API.
- `smoke_inference.py` — RTX 3060 guard, timing/memory metrics, generation, and WAV inspection.
- `tests/test_baseline.py` — eight focused unit tests using `unittest` (no new test dependency).
- `BASELINE.md` — this report.
- `.gitignore` — excludes `benchmark-results/baseline/` in addition to the existing WAV/model rules.

Generated evidence is in `benchmark-results/baseline/baseline.wav`, `benchmark-results/baseline/smoke_metrics.json`, and the additional batched run under `benchmark-results/baseline/best2/`; that directory is ignored by git.

## Asset and dependency validation

The model directory was supplied at runtime; no weights were downloaded or overwritten. All three safetensors files had header-declared sizes exactly equal to their actual file sizes:

| File | Bytes | Validation |
| --- | ---: | --- |
| `model.safetensors` | 2,201,743,416 | 415 entries; complete header/data extent |
| `vocoder.safetensors` | 182,957,428 | 145 entries; complete header/data extent |
| `voices.safetensors` | 1,789,343 | 10 entries; female and male voice keys present |

`config.json` parsed successfully (48 kHz, patch size 4, feature dimension 64). `tokenizer.json` loaded with vocabulary size 73,448 and encoded a probe successfully. Existing embedded packages included NumPy, SciPy, SoundFile, Tokenizers, Safetensors, and **pyloudnorm**; no package was installed. `ffmpeg` was present on `PATH`, so the reference optional Opus voice-conditioning branch was available and used by the default mastering call.

### Checkpoint compatibility finding

The fetched reference snippet strips `feat_decoder.estimator.` from estimator keys, but the published local checkpoint stores keys such as `feat_decoder.estimator.cond_proj.weight` while the inference module is named `estimator`. A key-set audit against the constructed module found:

- Literal longer-prefix strip: 87 missing and 87 extra keys.
- Compatibility strip of only `feat_decoder.`: **0 missing and 0 extra keys across 289 fused keys**.

The loader therefore selects the compatibility mapping for the published single-prefix layout and still performs a strict `load_state_dict` check. The literal reference mapping remains available through `rename_and_fuse_checkpoint(..., estimator_prefix="feat_decoder.estimator.")` for layouts that need it. This compatibility fix is documented rather than hidden. The checkpoint's `feat_encoder.special_token` is loaded as a persistent parameter, and Q/K/V plus gate/up projections are fused in checkpoint order.

## Commands

Absolute machine paths are intentionally replaced by placeholders in this shipped report. In PowerShell, the GPU filter must use PowerShell environment-variable syntax.

### GPU probe

```powershell
$env:CUDA_VISIBLE_DEVICES='1'
<embedded-python> -c "import torch; print(torch.cuda.device_count()); print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
```

Observed: one device, `NVIDIA GeForce RTX 3060`.

### Focused tests

```powershell
$env:CUDA_VISIBLE_DEVICES='1'
<embedded-python> -c "import os,sys; sys.path.insert(0,os.getcwd()); import unittest; suite=unittest.defaultTestLoader.discover('tests'); result=unittest.TextTestRunner(verbosity=2).run(suite); sys.exit(0 if result.wasSuccessful() else 1)"
```

Final result: **8 tests passed** (0.054 s). Coverage includes pause tokens, checkpoint fusion, full-vs-stepped causal RoPE attention, patch/flow shapes, autoregressive stop/cache stepping, full-vs-chunked vocoder decoding, guidance/candidate handling, and finite limited mastering.

### Real smoke inference

```powershell
$env:CUDA_VISIBLE_DEVICES='1'
<embedded-python> smoke_inference.py --model-dir '<model-dir>' --steps 2 --best-of 1 --text 'Hello.' --output 'benchmark-results/baseline/baseline.wav'
```

### Independent WAV inspection

```powershell
<embedded-python> -c "import soundfile as sf,numpy as np; p='benchmark-results/baseline/baseline.wav'; i=sf.info(p); x,sr=sf.read(p,dtype='float32'); print(i); print(x.shape,sr,len(x)/sr,float(x.min()),float(x.max()),float(np.sqrt(np.mean(x*x))),bool(np.isfinite(x).all()))"
```

## Measured result

| Measurement | Result |
| --- | --- |
| Status | `ok` |
| Input / voice / tone | `Hello.` / `caramel-2-female` / `normal` |
| Seed / flow steps / candidates | 697 / 2 / 1 |
| Schedule | `cosine125_180` |
| Model load time | 12.8731973 s |
| Generation time (engine and wall clock) | 6.2224579 s / 6.2225195 s |
| Total smoke time including load and inspection | 19.3615454 s |
| Peak CUDA allocated | 2,498,889,728 bytes (2,383.127 MiB) |
| Peak CUDA reserved | 2,585,788,416 bytes (2,466.000 MiB) |
| Final CUDA allocated | 2,408,658,944 bytes (2,297.076 MiB) |
| Generated patches | shape `[1, 32, 64]`; stop flag true |
| WAV | `benchmark-results/baseline/baseline.wav` |
| Format | WAV, signed 24-bit PCM (`PCM_24`) |
| Sample rate / channels | 48,000 Hz / 1 |
| Shape / frames | `(61440,)` / 61,440 |
| Duration | 1.280 s |
| Range | `[-0.8560516834, 0.8560516834]` |
| RMS / mean | 0.1508760452 / -0.0000930641 |
| Finite samples | yes |

The frame count is consistent with the configured vocoder upsampling product: 32 latent steps × 1920 = 61,440 samples.

### Additional batched candidate smoke

```powershell
$env:CUDA_VISIBLE_DEVICES='1'
<embedded-python> smoke_inference.py --model-dir '<model-dir>' --steps 2 --best-of 2 --text 'Hello.' --output 'benchmark-results/baseline/best2/baseline.wav'
```

This run also returned `status: ok`, exercised the batched autoregressive path and real candidate scoring, and selected candidate 0. It loaded in 10.6888036 s, generated in 6.5260578 s, and took 17.4255746 s total. Peak CUDA allocated was 2,498,889,728 bytes; peak reserved was 2,602,565,632 bytes (2,482.000 MiB). Its WAV is `benchmark-results/baseline/best2/baseline.wav`: mono 48 kHz PCM_24, 61,440 frames / 1.280 s, finite range `[-0.8560516834, 0.8560516834]`, RMS 0.1516115218.

## Errors and resolved probes

- An initial bash-style `CUDA_VISIBLE_DEVICES=1 <embedded-python> ...` probe was rejected by PowerShell (`The term 'CUDA_VISIBLE_DEVICES=1' is not recognized`). It was corrected to `$env:CUDA_VISIBLE_DEVICES='1'`; no inference ran in the failed probe.
- The Easy-Install embedded interpreter's isolated `_pth` configuration did not initially include the project directory, causing `ModuleNotFoundError: No module named 'caramel2_baseline'`. `smoke_inference.py` and the tests now add the project directory explicitly; no global install or Torch mutation was used.
- The first test pass had two fixture/mapping failures: the checkpoint test used the literal reference prefix instead of the published-layout compatibility prefix, and the synthetic vocoder fixture used a kernel inconsistent with the reference's fixed left padding. Both were corrected; the final eight-test run passed.
- The final inference emitted only the embedded PyTorch `pynvml` deprecation `FutureWarning`; there were no inference exceptions.

## Integration-safe API refactor rerun

After moving inference-context ownership out of the reusable engine and adding `synthesize`, the standalone smoke command was rerun with the same fixed input and settings. Result: **PASS**. The new artifact is `benchmark-results/baseline/refactored.wav`: mono 48 kHz PCM_24, 61,440 frames / 1.280 s, finite range `[-0.8560516834, 0.8560516834]`, RMS `0.1508760452`. Peak CUDA allocated remained `2,498,889,728` bytes. The rerun used one visible RTX 3060 and took 3.9048 s for generation after an 11.2543 s load. All 8 baseline unit tests passed after the refactor.

## Remaining verification / blockers

There is **no blocker to the requested baseline artifact**. Still unverified are default 16-step/four-candidate quality, real multi-candidate ranking, streaming playback, listening/ASR intelligibility, and numerical parity with MLX. Those require separate quality and benchmark runs. No ComfyUI core files, global packages, Torch installation, or model weights were modified.
