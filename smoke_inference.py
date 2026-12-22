#!/usr/bin/env python
"""Run one standalone Caramel 2 inference and inspect the resulting WAV."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

# The Easy-Install embedded interpreter uses an isolated _pth configuration.
# Add this project's directory explicitly without relying on PYTHONPATH.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from caramel2_baseline import CaramelEngine, STYLES, VOICES
from caramel2_baseline.audio import SCHEDULES


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return path.name


def _check_target_gpu() -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; the baseline smoke run requires the target GPU")
    count = torch.cuda.device_count()
    names = [torch.cuda.get_device_name(i) for i in range(count)]
    if count != 1 or "RTX 3060" not in names[0]:
        raise RuntimeError(
            "Refusing to run on an unfiltered or incorrect GPU; set "
            "CUDA_VISIBLE_DEVICES to the physical RTX 3060 index"
        )
    return {
        "device_name": names[0],
        "visible_device_count": count,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
        "capability": list(torch.cuda.get_device_capability(0)),
        "total_memory_bytes": int(torch.cuda.get_device_properties(0).total_memory),
    }


def _write_metrics(path: Path, metrics: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        default=os.environ.get("CARAMEL2_MODEL_DIR"),
        help="Directory containing the five Caramel 2 model files (or CARAMEL2_MODEL_DIR)",
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--text", default="Hello from Caramel 2.")
    parser.add_argument("--voice", choices=VOICES, default=VOICES[0])
    parser.add_argument("--style", choices=tuple(STYLES), default="normal")
    parser.add_argument("--schedule", choices=tuple(SCHEDULES), default="cosine125_180")
    parser.add_argument("--seed", type=int, default=697)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--best-of", type=int, default=1)
    parser.add_argument("--output", default="benchmark-results/baseline/baseline.wav")
    args = parser.parse_args()
    if not args.model_dir:
        parser.error("--model-dir or CARAMEL2_MODEL_DIR is required")
    if args.steps < 2:
        parser.error("--steps must be at least 2")
    if not 1 <= args.best_of <= 4:
        parser.error("--best-of must be between 1 and 4")

    output = Path(args.output)
    metrics_path = output.parent / "smoke_metrics.json"
    metrics = {
        "status": "running",
        "text": args.text,
        "voice": args.voice,
        "style": args.style,
        "schedule": args.schedule,
        "seed": args.seed,
        "steps": args.steps,
        "best_of": args.best_of,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "output": _display_path(output),
    }
    overall_start = time.perf_counter()
    try:
        if args.device == "cuda":
            metrics.update(_check_target_gpu())
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        load_start = time.perf_counter()
        engine = CaramelEngine(args.model_dir, device=args.device)
        metrics["load_seconds"] = time.perf_counter() - load_start
        if args.device == "cuda":
            torch.cuda.synchronize()
        generation_start = time.perf_counter()
        with torch.inference_mode():
            out_path, duration, generation_seconds = engine.generate(
                args.text,
                voice=args.voice,
                seed=args.seed,
                steps=args.steps,
                style=args.style,
                schedule=args.schedule,
                output=output,
                best_of=args.best_of,
            )
        generation_wall = time.perf_counter() - generation_start
        if args.device == "cuda":
            torch.cuda.synchronize()
            metrics["peak_cuda_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
            metrics["peak_cuda_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
            metrics["final_cuda_allocated_bytes"] = int(torch.cuda.memory_allocated())
        info = sf.info(str(out_path))
        audio, sample_rate = sf.read(str(out_path), dtype="float32")
        if audio.size == 0:
            raise RuntimeError("Generated WAV contains no samples")
        valid = (
            sample_rate == 48000
            and info.channels == 1
            and np.isfinite(audio).all()
            and float(np.max(np.abs(audio))) <= 1.0
        )
        if not valid:
            raise RuntimeError("Generated WAV failed shape/range/sample-rate validation")
        metrics.update(
            {
                "status": "ok",
                "wav": _display_path(out_path),
                "sample_rate": int(sample_rate),
                "channels": int(info.channels),
                "frames": int(info.frames),
                "duration_seconds": float(info.frames / sample_rate),
                "engine_duration_seconds": float(duration),
                "subtype": info.subtype,
                "shape": list(audio.shape),
                "range": [float(np.min(audio)), float(np.max(audio))],
                "mean": float(np.mean(audio)),
                "rms": float(np.sqrt(np.mean(audio * audio))),
                "finite": bool(np.isfinite(audio).all()),
                "generation_seconds": float(generation_seconds),
                "generation_wall_seconds": float(generation_wall),
                "generation_metadata": engine.last_generation,
            }
        )
    except Exception as exc:
        metrics["status"] = "error"
        metrics["error_type"] = type(exc).__name__
        metrics["error"] = str(exc)
        metrics["traceback"] = traceback.format_exc()
        if args.device == "cuda" and torch.cuda.is_available():
            metrics["peak_cuda_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
            metrics["peak_cuda_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
        _write_metrics(metrics_path, metrics)
        metrics["total_seconds"] = time.perf_counter() - overall_start
        _write_metrics(metrics_path, metrics)
        print(json.dumps(metrics, indent=2, sort_keys=True))
        return 1
    metrics["total_seconds"] = time.perf_counter() - overall_start
    _write_metrics(metrics_path, metrics)
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
