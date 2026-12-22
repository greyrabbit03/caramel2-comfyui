"""Standalone PyTorch inference baseline for Caramel 2."""

from .audio import guidance_schedule, master_audio, score_candidates
from .engine import (
    AUDIO_START_ID,
    BOS_ID,
    PAUSE_TOKENS,
    STYLES,
    VOICES,
    CaramelEngine,
    CaramelTokenizer,
)
from .model import CaramelAcousticModel, rename_and_fuse_checkpoint
from .vocoder import CaramelVocoder

__all__ = [
    "AUDIO_START_ID",
    "BOS_ID",
    "PAUSE_TOKENS",
    "STYLES",
    "VOICES",
    "CaramelAcousticModel",
    "CaramelEngine",
    "CaramelTokenizer",
    "CaramelVocoder",
    "guidance_schedule",
    "master_audio",
    "rename_and_fuse_checkpoint",
    "score_candidates",
]
