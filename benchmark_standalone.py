#!/usr/bin/env python3
"""Measure repeated Caramel 2 synthesis with fixed inputs and CUDA memory stats."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from caramel2_baseline import CaramelEngine, STYLES, VOICES
from caramel2_baseline.audio import SCHEDULES


def gpu_guard() -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the RTX 3060 benchmark")
    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(names) != 1 or "RTX 3060" not in names[0]:
        raise RuntimeError(
            "Benchmark requires exactly one visible RTX 3060; set CUDA_VISIBLE_DEVICES to its physical index"
        )
    return {
        "device": names[0],
        "visible_devices": len(names),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
        "capability": list(torch.cuda.get_device_capability(0)),
        "total_memory_bytes": int(torch.cuda.get_device_properties(0).total_memory),
    }


def audio_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output-dir", default="benchmark-results/standalone")
    parser.add_argument("--text", default="Hello from Caramel 2. This is a fixed benchmark line.")
    parser.add_argument("--voice", choices=VOICES, default=VOICES[0])
    parser.add_argument("--style", choices=tuple(STYLES), default="normal")
    parser.add_argument("--schedule", choices=tuple(SCHEDULES), default="cosine125_180")
    parser.add_argument("--seed", type=int, default=697)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--best-of", type=int, default=1, choices=range(1, 5))
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--master", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--codec-condition", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile-flow", action="store_true")
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("--steps must be at least 2")
    if args.runs < 1 or args.warmup < 0:
        parser.error("--runs must be positive and --warmup must be non-negative")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "status": "running",
        "config": vars(args),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "python": sys.version.split()[0],
    }
    try:
        report["gpu"] = gpu_guard()
        torch.cuda.synchronize()
        load_start = time.perf_counter()
        engine = CaramelEngine(args.model_dir, device="cuda", compile_flow=args.compile_flow)
        torch.cuda.synchronize()
        report["load_seconds"] = time.perf_counter() - load_start

        def run_once(index: int, warmup: bool) -> dict:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            with torch.inference_mode():
                wav, metadata = engine.synthesize(
                    args.text,
                    voice=args.voice,
                    seed=args.seed,
                    steps=args.steps,
                    style=args.style,
                    schedule=args.schedule,
                    best_of=args.best_of,
                    master=args.master,
                    codec_condition=args.codec_condition,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            wav_path = output_dir / f"run_{index:02d}{'_warmup' if warmup else ''}.wav"
            sf.write(wav_path, wav, 48000, subtype="PCM_24")
            return {
                "index": index,
                "warmup": warmup,
                "seconds": elapsed,
                "frames": int(len(wav)),
                "sample_rate": 48000,
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else 0,
                "sha256": audio_hash(wav_path),
                "range": [float(np.min(wav)), float(np.max(wav))],
                "rms": float(np.sqrt(np.mean(wav * wav))),
                "finite": bool(np.isfinite(wav).all()),
                "metadata": metadata,
            }

        cold = []
        for index in range(args.warmup):
            cold.append(run_once(index, True))
        measured = [run_once(args.warmup + index, False) for index in range(args.runs)]
        times = [run["seconds"] for run in measured]
        report.update(
            {
                "status": "ok",
                "cold_runs": cold,
                "runs": measured,
                "median_seconds": statistics.median(times),
                "min_seconds": min(times),
                "max_seconds": max(times),
                "median_peak_allocated_bytes": int(statistics.median(run["peak_allocated_bytes"] for run in measured)),
                "median_peak_reserved_bytes": int(statistics.median(run["peak_reserved_bytes"] for run in measured)),
                "hashes_identical": len({run["sha256"] for run in measured}) == 1,
                "audio_valid": all(run["finite"] and run["frames"] > 0 for run in measured),
            }
        )
    except Exception as exc:
        report["status"] = "error"
        report["error_type"] = type(exc).__name__
        report["error"] = str(exc)
        report["traceback"] = __import__("traceback").format_exc()
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
