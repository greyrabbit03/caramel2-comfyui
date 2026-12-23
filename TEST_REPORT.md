# Test report

**Date:** 2026-12-23
**Environment:** ComfyUI `0.49.3`, frontend `1.61.21`, Python `3.12.10`, PyTorch `2.8.0+cu128`, one visible RTX 3060.

## Status legend

`PASS` = executed and inspected; `PARTIAL` = executed with a stated limitation; `NOT RUN` = not executed; `BLOCKED` = exact blocker recorded.

## Unit and static checks

| Check | Status | Evidence |
| --- | --- | --- |
| Python compilation for nodes, engine, scripts | PASS | `py_compile` exit code 0 |
| Baseline unit tests | PASS | 8 tests passed |
| Node unit tests | PASS | 16 tests passed, including complete/partial/empty model detection, automatic download arguments, and failure handling |
| Complete local unittest discovery | PASS | 24 tests passed with `python -m unittest discover -s tests -v` in the ComfyUI embedded environment |
| Pytest collection and execution | PASS | 24 tests passed with `python -m pytest tests -q`; the pytest 8+ plugin avoids importing the ComfyUI root as a top-level test package |
| Fresh-copy validation | PASS | Clean temporary copy without Git, weights, WAVs, logs, or caches: package validator passed and all 24 pytest tests passed |
| SVG XML and accessibility title | PASS | `scripts/validate_package.py` / XML parser |
| Package structure and workflow JSON | PASS | `python scripts/validate_package.py` passed |

The pytest plugin changes collection only; it does not alter the ComfyUI entrypoint or node execution. A plain Python interpreter still needs `requirements.txt` (including `pyloudnorm`) and `requirements-dev.txt` for pytest. Without those dependencies, the mastering test cannot run.

## Registration and schema

| Check | Status | Evidence |
| --- | --- | --- |
| Clean import with only `ComfyUI-Caramel2` whitelisted | PASS | Server import time 0.1 s; no pack import error |
| `GET /object_info/Caramel2Loader` | PASS | Returned `device`, `compile_flow`, optional/default-on `auto_download`, and `CARAMEL2_MODEL` output |
| `GET /object_info/Caramel2Generate` | PASS | Returned all declared inputs and `AUDIO` output |
| `GET /object_info/Caramel2SaveWAV` | PASS | Returned output-node schema and hidden prompt fields |
| V3 schema validation | PASS | Offline `Schema.validate()` / `VALIDATE_CLASS()` checks |

## Real inference and workflows

| Check | Status | Evidence |
| --- | --- | --- |
| Standalone RTX 3060 smoke inference | PASS | `benchmark-results/baseline/baseline.wav`; valid mono 48 kHz PCM_24 |
| Standalone refactor rerun | PASS | `benchmark-results/baseline/refactored.wav`; same valid audio statistics |
| Single-voice API workflow | PASS | `single_00001.wav`, then final `single_00003.wav`; no cached nodes |
| Dialogue API workflow | PASS | Female and male WAVs produced by one loader |
| Fast API workflow | PASS | `benchmark_00001.wav` |
| Compiled fast API workflow | PASS | `benchmark_00002.wav`; loader `compile_flow=true` |
| UI workflow load (MarkdownNote) | PASS | All three current auto-download UI JSON files imported into an isolated ComfyUI `1.61.21` frontend; loader widgets showed `auto_download=true` |
| MarkdownNote rendering and layout | PASS | Current coordinate audit found no overlaps; all three full-canvas exports were inspected and show readable notes, group titles, and the new toggle |
| UI workflow re-execution | PASS | Earlier frontend queue produced `single_00002.wav` and final `single_00004.wav`; the updated loader also completed an isolated offline API workflow |
| Updated loader offline API workflow | PASS | Isolated current pack on RTX 3060 with `HF_HUB_OFFLINE=1`; `single_00001.wav` produced without a download |
| Output inspection | PASS | All previously inspected WAVs are 48 kHz, mono, PCM_24, finite, nonempty |

## Failure-path tests

| Check | Status | Evidence |
| --- | --- | --- |
| Missing model directory/files | PASS | Manual mode returns actionable errors; automatic mode downloads missing/empty files in mocked tests |
| Download failure | PASS | Mocked network failure identifies the file and suggests checking the connection or manual mode |
| Real small-file auto-download | PASS | Downloaded and parsed the pinned `config.json` (4,171 bytes) in a temporary model directory; a complete set made no second request |
| Empty/nonfinite/nonmono audio | PASS | Generate validation tests |
| Output path traversal and unsafe filename | PASS | SaveWAV tests confirm no write occurs |
| Invalid sample rate/dtype | PASS | SaveWAV validation tests |
| Initial UI widget-order issue | PASS after fix | Frontend-added seed control value is included in UI JSON and excluded from API JSON |

## Performance and quality

See `OPTIMIZATION_REPORT.md` for the complete measured table. The accepted opt-in flow compilation result is 8.814 s eager median versus 3.978 s compiled median, with unchanged peak allocated memory in the fixed run. Listening/ASR quality is `NOT RUN`; waveform correlation and loudness are `PARTIAL` evidence only.

## Remaining not-run checks

- Listening and ASR intelligibility comparison.
- Numerical parity with upstream MLX.
- CPU end-to-end inference.
- Native subgraph save/reload round-trip.
- Clean-install test in a second ComfyUI environment.
- Full-checkpoint automatic download and interrupted-download recovery (the real `config.json` path and mocked large-file paths are tested).
- Other GPUs, drivers, ComfyUI versions, and frontend versions.
- GitHub Actions workflow execution (not run; no push or publish performed).
