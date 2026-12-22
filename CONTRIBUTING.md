# Contributing

Thanks for improving the Caramel 2 ComfyUI node pack.

## Before you start

- Read `README.md`, `COMPATIBILITY`, and `TEST_REPORT.md`.
- Open an issue for large feature changes or compatibility problems.
- Keep changes focused and reversible.
- Do not commit model weights, generated audio, caches, secrets, or large logs.
- Do not add network requests, telemetry, or automatic model downloads.

## Development checks

```bash
python -m unittest discover -s tests -v
python scripts/validate_package.py
```

The optional pytest runner requires `requirements-dev.txt` (pytest 8 or newer) and is the command used by CI:

```bash
python -m pytest tests -q
```

For inference changes, run the standalone baseline and the relevant ComfyUI workflow on the target hardware. Record the environment, fixed seed, warm-run timings, peak memory, and output quality comparison. Do not claim a speed or VRAM improvement without measurements.

## Pull requests

- Describe the behavior change and the reason for it.
- List tests run and any remaining limitations.
- Update `CHANGELOG.md`, documentation, and workflow examples when user-facing behavior changes.
- Preserve upstream attribution in `NOTICE` and modification notices in derived source files.
