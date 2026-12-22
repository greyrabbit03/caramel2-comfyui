# Licenses and attribution

## Caramel 2

- Model and upstream inference code: https://github.com/naklecha/caramel-2
- Weights: https://huggingface.co/naklecha/caramel-2
- Copyright 2026 Cloudy Softwares Inc. (https://cloudy.so)
- Apache License 2.0; see `LICENSE` and `NOTICE`.
- Distilled from VoxCPM2 by OpenBMB (Apache License 2.0).

This repository contains a modified PyTorch adaptation of the upstream inference
code. The modification notice is recorded in `NOTICE` as required by Apache 2.0.
Model weights and generated audio are not included in the GitHub package.

## Project code

The ComfyUI node pack, workflows, tests, documentation, and SVG assets are
provided under Apache License 2.0; see `LICENSE`.

## Runtime dependencies

Dependencies retain their own licenses. This project does not redistribute the
dependency binaries or model weights. Common dependencies include PyTorch (BSD
3-Clause), Tokenizers (Apache 2.0), NumPy (BSD 3-Clause), SciPy (BSD 3-Clause),
SoundFile (BSD 3-Clause), Safetensors (Apache 2.0), and ComfyUI (GPL-3.0-or-later).
Check the license of each installed dependency before redistribution.

## Branding

`assets/banner.svg` and `assets/icon.svg` are original project graphics. They do
not incorporate third-party logos or model output imagery.
