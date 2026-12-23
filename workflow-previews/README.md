# Workflow previews

High-resolution images exported from ComfyUI `1.61.21` after importing the current UI workflows, including the default-on `auto_download` loader toggle. The JSON files in `../workflows/` are the source of truth; these images are visual references. Embedded workflow/UUID metadata was removed without changing the pixels.

- [Single voice](01-single-voice.png)
- [Dialogue — two voices](02-dialogue.png)
- [Fast benchmark](03-fast-benchmark.png)

Each workflow contains a `MarkdownNote` with setup steps, workflow-specific settings, and Caramel 2 prompting guidance. The visual review confirmed aligned groups, clear separation between the note and execution groups, and no overlapping node or group rectangles. Execution nodes start 80 px below each group origin so ComfyUI's colored group titles remain fully visible. API companions remain execution-only.
