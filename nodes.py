"""Caramel 2 nodes for the ComfyUI V3 API.

The engine is imported and constructed only when :class:`Caramel2Loader` is
executed. Importing this module never loads model weights or downloads files;
model downloads happen only during loader execution when auto-download is enabled (the default).
"""

from __future__ import annotations

from numbers import Integral
from pathlib import Path
import threading
from typing import Any

import comfy.model_management
import folder_paths
import numpy as np
import soundfile as sf
import torch
from comfy_api.latest import ComfyExtension, io, ui


CARAMEL2_MODEL = io.Custom("CARAMEL2_MODEL")
SAMPLE_RATE = 48000
MODEL_REPOSITORY = "naklecha/caramel-2"
MODEL_REVISION = "c9d3330b16626cbbf49339387c67386326aed792"
MODEL_FILES = (
    "config.json",
    "tokenizer.json",
    "model.safetensors",
    "vocoder.safetensors",
    "voices.safetensors",
)
_DOWNLOAD_LOCK = threading.Lock()
VOICES = ("caramel-2-female", "caramel-2-male")
TONES = ("normal", "thinking", "happy", "excited", "serious", "shout")
SCHEDULES = ("cosine125_180", "cosine130_185", "linear120_185", "flat125")


def _engine_class() -> type:
    """Import the baseline lazily, in both package and direct-module use."""
    if __package__:
        from .caramel2_baseline.engine import CaramelEngine
    else:
        from caramel2_baseline.engine import CaramelEngine
    return CaramelEngine


def _model_directory() -> Path:
    # This is deliberately the only model location accepted by the loader.
    return Path(folder_paths.models_dir) / "caramel2"


def _missing_model_files(directory: Path) -> list[str]:
    """Return absent, non-file, or empty model files without reading weights."""
    missing = []
    for name in MODEL_FILES:
        path = directory / name
        try:
            if not path.is_file() or path.stat().st_size == 0:
                missing.append(name)
        except OSError:
            missing.append(name)
    return missing


def _download_model_files(directory: Path, missing: list[str]) -> None:
    """Download only missing files into ComfyUI's caramel2 model directory."""
    # ComfyUI can execute more than one graph in a process. Serialize checks and
    # downloads so two loaders do not fetch the same large file simultaneously.
    with _DOWNLOAD_LOCK:
        currently_missing = set(_missing_model_files(directory))
        missing = [name for name in missing if name in currently_missing]
        if not missing:
            return
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise ImportError(
                "Caramel2Loader: auto_download requires huggingface_hub. "
                "Install requirements.txt in ComfyUI's Python environment, or "
                "disable auto_download and place the five files manually."
            ) from exc

        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RuntimeError(
                f"Caramel2Loader: could not create model directory {directory}: {exc}"
            ) from exc

        for name in missing:
            try:
                hf_hub_download(
                    repo_id=MODEL_REPOSITORY,
                    filename=name,
                    revision=MODEL_REVISION,
                    local_dir=str(directory),
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Caramel2Loader: could not download {name} from "
                    f"{MODEL_REPOSITORY} at revision {MODEL_REVISION}: {exc}. "
                    "Check the network connection, or disable auto_download and "
                    "place the file manually in ComfyUI/models/caramel2."
                ) from exc
            target = directory / name
            try:
                complete = target.is_file() and target.stat().st_size > 0
            except OSError:
                complete = False
            if not complete:
                raise RuntimeError(
                    f"Caramel2Loader: download of {name} did not produce a nonempty "
                    f"file at {target}. Check the network connection and try again."
                )


def _require_model_files(directory: Path, auto_download: bool = True) -> None:
    missing = _missing_model_files(directory)
    if not missing:
        return
    if not auto_download:
        if not directory.is_dir():
            raise FileNotFoundError(
                "Caramel2Loader: Caramel 2 model directory was not found at "
                f"{directory}. Place the five required files in ComfyUI's "
                "models/caramel2 directory, or enable auto_download."
            )
        raise FileNotFoundError(
            "Caramel2Loader: missing or empty required model file(s) in "
            f"{directory}: {', '.join(missing)}. Enable auto_download or add "
            "the complete local model set manually."
        )

    _download_model_files(directory, missing)
    remaining = _missing_model_files(directory)
    if remaining:
        raise FileNotFoundError(
            "Caramel2Loader: model files are still missing or empty after "
            f"download in {directory}: {', '.join(remaining)}."
        )


def _selected_device(device: str) -> Any:
    if device == "cuda":
        # Respect ComfyUI's launcher/device filtering (including the 3060 setup).
        return comfy.model_management.get_torch_device()
    if device == "cpu":
        return "cpu"
    raise ValueError(f"Caramel2Loader: unsupported device {device!r}; choose cuda or cpu.")


def _mono_audio(wav: Any) -> torch.Tensor:
    """Validate an engine waveform and return float32 CPU audio as [1, 1, T]."""
    if wav is None:
        raise ValueError("Caramel2Generate: the engine returned no audio waveform.")

    if isinstance(wav, torch.Tensor):
        if wav.ndim != 1:
            raise ValueError(
                "Caramel2Generate: expected a mono 1-D waveform from the engine; "
                f"got shape {tuple(wav.shape)}."
            )
        if wav.dtype == torch.bool or torch.is_complex(wav):
            raise ValueError("Caramel2Generate: audio waveform must be real numeric samples.")
        try:
            waveform = wav.detach().to(device="cpu", dtype=torch.float32)
        except (TypeError, RuntimeError) as exc:
            raise ValueError("Caramel2Generate: could not convert the audio waveform.") from exc
    else:
        try:
            array = np.asarray(wav)
        except (TypeError, ValueError) as exc:
            raise ValueError("Caramel2Generate: invalid audio waveform returned by the engine.") from exc
        if array.ndim != 1:
            raise ValueError(
                "Caramel2Generate: expected a mono 1-D waveform from the engine; "
                f"got shape {array.shape}."
            )
        if array.dtype.kind not in "fiu":
            raise ValueError("Caramel2Generate: audio waveform must be real numeric samples.")
        try:
            waveform = torch.from_numpy(array).to(device="cpu", dtype=torch.float32)
        except (TypeError, RuntimeError, ValueError) as exc:
            raise ValueError("Caramel2Generate: could not convert the audio waveform.") from exc

    if waveform.numel() == 0:
        raise ValueError("Caramel2Generate: the engine returned an empty audio waveform.")
    if not bool(torch.isfinite(waveform).all().item()):
        raise ValueError("Caramel2Generate: audio waveform contains NaN or infinite samples.")
    return waveform.reshape(1, 1, -1).contiguous()


def _audio_for_save(audio: Any) -> tuple[np.ndarray, int]:
    """Validate a native ComfyUI AUDIO value and return [B, C, T] float32 data."""
    if not isinstance(audio, dict):
        raise ValueError("Caramel2SaveWAV: input must be a ComfyUI AUDIO value.")
    waveform = audio.get("waveform")
    sample_rate = audio.get("sample_rate")
    if not isinstance(waveform, torch.Tensor):
        raise ValueError("Caramel2SaveWAV: AUDIO.waveform must be a torch.Tensor.")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, Integral) or sample_rate <= 0:
        raise ValueError("Caramel2SaveWAV: AUDIO.sample_rate must be a positive integer.")
    if waveform.ndim != 3:
        raise ValueError(
            "Caramel2SaveWAV: AUDIO.waveform must have shape [batch, channels, time]; "
            f"got {tuple(waveform.shape)}."
        )
    batch, channels, frames = waveform.shape
    if batch == 0 or frames == 0:
        raise ValueError("Caramel2SaveWAV: AUDIO.waveform must contain at least one sample.")
    if channels not in (1, 2):
        raise ValueError(
            f"Caramel2SaveWAV: AUDIO.waveform must be mono or stereo; got {channels} channels."
        )
    if not torch.is_floating_point(waveform):
        raise ValueError("Caramel2SaveWAV: AUDIO.waveform must have a floating-point dtype.")
    try:
        array = waveform.detach().to(device="cpu", dtype=torch.float32).numpy()
    except (TypeError, RuntimeError, ValueError) as exc:
        raise ValueError("Caramel2SaveWAV: could not convert AUDIO.waveform to CPU audio.") from exc
    if not np.isfinite(array).all():
        raise ValueError("Caramel2SaveWAV: AUDIO.waveform contains NaN or infinite samples.")
    return array, int(sample_rate)


def _ensure_within_output(output_dir: str, target: Path) -> None:
    """Reject path traversal and symlink escapes before creating a WAV file."""
    root = Path(output_dir).resolve()
    resolved = target.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            "Caramel2SaveWAV: filename_prefix resolves outside the ComfyUI output directory."
        ) from exc


class Caramel2Loader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="Caramel2Loader",
            display_name="Caramel2 Loader",
            category="audio/caramel2",
            description="Load Caramel 2 from ComfyUI models/caramel2, downloading missing files when enabled.",
            inputs=[
                io.Combo.Input(
                    "device",
                    options=["cuda", "cpu"],
                    default="cuda",
                    tooltip="Use ComfyUI's selected CUDA device, or CPU.",
                ),
                io.Boolean.Input(
                    "compile_flow",
                    default=False,
                    tooltip="Opt-in TorchInductor flow compilation. First run is slower; warm runs are faster and may differ numerically.",
                ),
                io.Boolean.Input(
                    "auto_download",
                    optional=True,
                    default=True,
                    tooltip="Automatically download missing or empty model files from naklecha/caramel-2 into ComfyUI/models/caramel2. Existing nonempty files are kept.",
                ),
            ],
            outputs=[CARAMEL2_MODEL.Output("model", display_name="model")],
        )

    @classmethod
    def execute(cls, device: str, compile_flow: bool = False, auto_download: bool = True) -> io.NodeOutput:
        directory = _model_directory()
        _require_model_files(directory, auto_download=auto_download)
        selected_device = _selected_device(device)
        try:
            engine_class = _engine_class()
        except ImportError as exc:
            raise ImportError(
                "Caramel2Loader: could not import the Caramel 2 engine. "
                "Install the dependencies in requirements.txt in ComfyUI's environment."
            ) from exc
        engine = engine_class(weights_dir=directory, device=selected_device, compile_flow=compile_flow)
        return io.NodeOutput(engine)


class Caramel2Generate(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="Caramel2Generate",
            display_name="Caramel2 Generate",
            category="audio/caramel2",
            description="Synthesize 48 kHz mono audio with the local Caramel 2 engine.",
            inputs=[
                CARAMEL2_MODEL.Input("model", tooltip="Engine returned by Caramel2Loader."),
                io.String.Input("text", multiline=True, default=""),
                io.Combo.Input("voice", options=list(VOICES), default=VOICES[0]),
                io.Combo.Input("tone", options=list(TONES), default="normal"),
                io.Combo.Input("schedule", options=list(SCHEDULES), default=SCHEDULES[0]),
                io.Int.Input("seed", default=697, min=0, max=0xFFFFFFFF),
                io.Int.Input("steps", default=16, min=2, max=128),
                io.Int.Input("best_of", default=4, min=1, max=4),
                io.Boolean.Input("master", default=True),
                io.Boolean.Input("codec_condition", default=True),
            ],
            outputs=[io.Audio.Output("audio")],
        )

    @classmethod
    def execute(
        cls,
        model: Any,
        text: str,
        voice: str,
        tone: str,
        schedule: str,
        seed: int,
        steps: int,
        best_of: int,
        master: bool,
        codec_condition: bool,
    ) -> io.NodeOutput:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Caramel2Generate: text cannot be empty.")
        if not hasattr(model, "synthesize") or not callable(model.synthesize):
            raise ValueError("Caramel2Generate: model must be an engine from Caramel2Loader.")
        wav, _metadata = model.synthesize(
            text=text,
            voice=voice,
            seed=seed,
            steps=steps,
            style=tone,
            schedule=schedule,
            best_of=best_of,
            master=master,
            codec_condition=codec_condition,
        )
        waveform = _mono_audio(wav)
        return io.NodeOutput({"waveform": waveform, "sample_rate": SAMPLE_RATE})


class Caramel2SaveWAV(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="Caramel2SaveWAV",
            display_name="Caramel2 Save WAV",
            category="audio/caramel2",
            description="Save native ComfyUI audio as PCM_24 WAV beneath the output directory.",
            inputs=[
                io.Audio.Input("audio"),
                io.String.Input("filename_prefix", default="audio/Caramel2"),
            ],
            outputs=[],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, audio: Any, filename_prefix: str) -> io.NodeOutput:
        if not isinstance(filename_prefix, str) or not filename_prefix.strip():
            raise ValueError("Caramel2SaveWAV: filename_prefix cannot be empty.")
        array, sample_rate = _audio_for_save(audio)
        output_dir = folder_paths.get_output_directory()
        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, output_dir
        )
        output_folder = Path(full_output_folder)
        _ensure_within_output(output_dir, output_folder)
        output_folder.mkdir(parents=True, exist_ok=True)

        results = []
        for batch_number in range(array.shape[0]):
            filename_with_batch = filename.replace("%batch_num%", str(batch_number))
            file = f"{filename_with_batch}_{counter:05d}.wav"
            if Path(file).name != file or file in {".", ".."}:
                raise ValueError("Caramel2SaveWAV: filename_prefix produced an unsafe filename.")
            output_path = output_folder / file
            _ensure_within_output(output_dir, output_path)
            # soundfile expects [frames, channels], unlike ComfyUI's [B, C, T].
            samples = np.ascontiguousarray(array[batch_number].T)
            try:
                sf.write(str(output_path), samples, sample_rate, subtype="PCM_24")
            except (OSError, sf.LibsndfileError) as exc:
                raise RuntimeError(f"Caramel2SaveWAV: could not write WAV file {output_path}.") from exc
            results.append(ui.SavedResult(file, subfolder, io.FolderType.output))
            counter += 1
        return io.NodeOutput(ui=ui.SavedAudios(results))


class Caramel2Extension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [Caramel2Loader, Caramel2Generate, Caramel2SaveWAV]


async def comfy_entrypoint() -> Caramel2Extension:
    return Caramel2Extension()


__all__ = [
    "Caramel2Extension",
    "Caramel2Generate",
    "Caramel2Loader",
    "Caramel2SaveWAV",
    "comfy_entrypoint",
]
