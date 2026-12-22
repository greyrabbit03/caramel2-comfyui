"""Caramel 2 ComfyUI custom-node pack (V3 API)."""

from .nodes import (
    Caramel2Extension,
    Caramel2Generate,
    Caramel2Loader,
    Caramel2SaveWAV,
    comfy_entrypoint,
)

__all__ = [
    "Caramel2Extension",
    "Caramel2Generate",
    "Caramel2Loader",
    "Caramel2SaveWAV",
    "comfy_entrypoint",
]
