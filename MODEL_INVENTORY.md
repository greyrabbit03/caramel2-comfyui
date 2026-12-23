# Model inventory

**Model:** `naklecha/caramel-2`
**Local ComfyUI directory:** `models/caramel2`
**Probe date:** 2026-12-23

| Component | Required file | Status |
| --- | --- | --- |
| Model configuration | `config.json` | Present; parsed successfully |
| Tokenizer | `tokenizer.json` | Download complete; BPE tokenizer and Caramel-specific special-token handling confirmed by static audit |
| Acoustic model | `model.safetensors` | Download complete; header audit: 415 BF16 tensors, 1,100,845,632 parameters |
| Vocoder | `vocoder.safetensors` | Download complete; header audit: 145 FP32 tensors, 45,736,449 parameters |
| Voice conditioning | `voices.safetensors` | Download complete; header audit: 10 tensors (8 BF16 caches, 2 FP32 voice vectors) |

## Verified file sizes and revisions

- `model.safetensors`: 2,201,743,416 bytes.
- `vocoder.safetensors`: 182,957,428 bytes.
- `voices.safetensors`: 1,789,343 bytes.
- `tokenizer.json`: 3,676,772 bytes.
- `config.json`: 4,171 bytes.
- Upstream code commit: `f44268ee688ffb1d857c65905e0e35a5e5dd30f8`.
- Hugging Face revision: `c9d3330b16626cbbf49339387c67386326aed792`.

Header inspection verifies structure and dtype, not end-to-end readability or inference parity. The remaining runtime load checks are still required.

## Required layout

All five files must remain together in ComfyUI's `models/caramel2` directory. The loader resolves this directory through ComfyUI's model folder API and checks for missing, non-file, or empty files before constructing the engine. With `auto_download=true` (the default), it downloads only those files from the pinned Hugging Face revision; with `auto_download=false`, it reports actionable manual-setup errors. Importing the node pack never downloads weights.

## Integrity checklist

- [ ] Confirm every file is complete and nonzero.
- [ ] Open both safetensors files with `safetensors` and inspect key counts/shapes/dtypes.
- [ ] Load tokenizer and JSON config.
- [ ] Verify expected voice keys for female and male conditioning.
- [ ] Record SHA-256 hashes in local benchmark evidence, not in the GitHub repository.
- [ ] Confirm no file was overwritten during setup.
