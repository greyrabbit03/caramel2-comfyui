# Task: Caramel 2 ComfyUI nodes

## Objective
Build, test, document, benchmark, and package a ComfyUI custom-node pack for `naklecha/caramel-2`, with an NVIDIA/RTX 3060 inference path and local model weights isolated in ComfyUI's `models/caramel2` directory.

## Success criteria
- A real standalone inference artifact is produced and inspected before node implementation.
- New nodes use the installed ComfyUI V3 API and register without import-time model loads or downloads; loader execution can automatically fetch missing files when enabled.
- A saved workflow reloads and re-executes end to end, producing valid 48 kHz audio.
- Workflows are neatly grouped, documented with Markdown notes, and shipped as JSON.
- Baseline and optimized runs use at least three warm repetitions, fixed inputs/seeds, medians, peak memory, and a quality comparison.
- The repository contains code, tests, workflows, SVG branding, licenses, changelog, compatibility notes, and honest verified/partial/not-verified status.
- No model weights, generated audio, caches, secrets, or large logs are committed.

## Constraints
- Target GPU: RTX 3060. Do not use the other GPU.
- Model files: only ComfyUI's `models/caramel2` directory, including automatic downloads.
- Do not modify ComfyUI core, overwrite existing nonempty weights, or install globally.
- Follow the local Agent Lattice ComfyUI Engineer skill pack.
- Keep the project free of absolute machine paths in shipped documentation and source.

## Out of scope
- Training or fine-tuning Caramel 2.
- Publishing to GitHub or creating a release tag.
- Benchmarking on hardware other than the local RTX 3060.
