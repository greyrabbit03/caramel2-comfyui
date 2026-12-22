# Security policy

## Supported versions

Security fixes are applied to the latest release and `main`. Older releases may not receive backports.

## Reporting a vulnerability

Do not open a public issue for a security vulnerability. Contact the repository maintainer through a private GitHub security advisory or another private maintainer channel.

Include:

- A description of the issue and affected version.
- Reproduction steps or a minimal proof of concept.
- Potential impact and recommended mitigation.

## Local safety notes

- Model weights are loaded from local safetensors files; do not replace them with untrusted pickle checkpoints.
- The node pack performs no network requests and does not download models during execution.
- Combo values that influence filenames are validated before use.
- Generated audio and model weights should be treated as local artifacts and excluded from source control.
