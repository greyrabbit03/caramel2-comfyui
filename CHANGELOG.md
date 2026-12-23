# Changelog

## [Unreleased]

### Added

- V3 `Caramel2Loader`, `Caramel2Generate`, and `Caramel2SaveWAV` nodes.
- PyTorch Caramel 2 inference engine with local `models/caramel2` weight loading.
- Single-voice, dialogue, and fast-benchmark UI/API workflows with notes and groups.
- Original SVG banner and icon, tests, documentation, and GitHub metadata.
- Apache-2.0 license and Cloudy/OpenBMB attribution notices.
- Opt-in flow compilation with measured RTX 3060 benchmark results.
- Default-on `auto_download` loader option that detects missing or empty model files and fetches only those files into `models/caramel2`; manual/offline mode remains available.

### Changed

- Added an integration-safe `synthesize` API and explicit inference-context ownership.
- Added pytest 8+ collection compatibility for the ComfyUI package root; unittest remains available without a test dependency.
- Replaced plain workflow notes with `MarkdownNote` nodes containing setup and upstream prompting guidance, added high-resolution layout previews, and increased group-header clearance so titles are not covered by nodes.

### Validation

- 24 unittest tests and 24 pytest tests pass in the configured runtime; package and workflow-layout validation also pass.
- ComfyUI registration, API workflows, and UI reload/re-execution pass on RTX 3060.
- Opt-in compiled flow median: 3.978 s versus 8.814 s eager; see `OPTIMIZATION_REPORT.md`.
- Listening/ASR quality and MLX numerical parity remain not verified.
