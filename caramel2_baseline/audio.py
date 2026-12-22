"""Guidance schedules, candidate selection, and output audio mastering."""

from __future__ import annotations

import math
import shutil
import subprocess
from typing import List, Tuple

import numpy as np
from scipy import ndimage, signal

try:
    import pyloudnorm as pyln
except ImportError:  # Report the dependency explicitly when mastering is requested.
    pyln = None


SAMPLE_RATE = 48000
SCHEDULES = {
    "cosine125_180": ("cosine", 1.25, 1.80),
    "cosine130_185": ("cosine", 1.30, 1.85),
    "linear120_185": ("linear", 1.20, 1.85),
    "flat125": ("flat", 1.25, 1.25),
}


def guidance_schedule(
    n_steps: int, name: str = "cosine125_180"
) -> Tuple[np.ndarray, np.ndarray, int]:
    if name not in SCHEDULES:
        raise ValueError(f"Unknown guidance schedule {name!r}")
    kind, lo, hi = SCHEDULES[name]
    t = np.linspace(1.0, 0.0, n_steps + 1, dtype=np.float32)
    t = t + (np.cos(math.pi / 2.0 * t) - 1.0 + t)
    zero = max(1, int((n_steps + 1) * 0.04))
    weights = [0.0] * zero
    for i in range(n_steps - zero):
        u = i / max(1, n_steps - zero - 1)
        if kind == "cosine":
            u = (1.0 - math.cos(math.pi * u)) / 2.0
        elif kind == "flat":
            u = 0.0
        weights.append(lo + (hi - lo) * u)
    return t, np.asarray(weights, dtype=np.float32), zero


def _opus_voice_condition(y: np.ndarray, rate: int) -> Tuple[np.ndarray, bool]:
    """Apply the reference's optional Opus voice-conditioner when available."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return y, False
    scale = min(1.0, 0.80 / max(float(np.max(np.abs(y))), 1e-9))
    fmt = ["-f", "f32le", "-ar", str(rate), "-ac", "1"]
    base = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"]
    encoded = subprocess.check_output(
        base
        + fmt
        + [
            "-i",
            "-",
            "-c:a",
            "libopus",
            "-application",
            "voip",
            "-b:a",
            "48k",
            "-frame_duration",
            "20",
            "-vbr",
            "on",
            "-f",
            "ogg",
            "-",
        ],
        input=(y * scale).astype("<f4").tobytes(),
    )
    decoded = subprocess.check_output(
        base + ["-f", "ogg", "-c:a", "libopus", "-i", "-"] + fmt + ["-"],
        input=encoded,
    )
    return np.frombuffer(decoded, "<f4").astype(np.float64)[: len(y)] / scale, True


def master_audio(
    audio: np.ndarray,
    rate: int = SAMPLE_RATE,
    target_lufs: float = -16.0,
    codec_condition: bool = True,
) -> np.ndarray:
    """High-pass/presence condition, normalize loudness, and limit peaks.

    This follows the reference single-gain LUFS path.  If pyloudnorm is not
    installed, an ImportError is raised rather than silently substituting a
    different loudness algorithm.
    """
    if pyln is None:
        raise ImportError(
            "pyloudnorm is required for Caramel 2 mastering; install it in the "
            "embedded environment or provide the dependency before inference"
        )
    x = np.asarray(audio, dtype=np.float64)
    if x.size == 0:
        return x.astype(np.float32)
    if np.max(np.abs(x)) < 0.001:
        return x.astype(np.float32)

    # Clean voice high-pass at 72 Hz and a subtle presence shelf at 2.7 kHz.
    sos = signal.butter(2, 72, btype="highpass", fs=rate, output="sos")
    y = signal.sosfilt(sos, x)
    w = 2.0 * math.pi * 2700.0 / rate
    a = 10.0 ** (1.0 / 40.0)
    alpha = math.sin(w) / 1.6
    mid = -2.0 * math.cos(w)
    y = signal.lfilter(
        [1.0 + alpha * a, mid, 1.0 - alpha * a],
        [1.0 + alpha / a, mid, 1.0 - alpha / a],
        y,
    )

    codec_used = False
    if codec_condition:
        y, codec_used = _opus_voice_condition(y, rate)
    # Keep the variable explicit: codec conditioning is optional in the
    # reference, and its absence is not an audio-quality failure.
    _ = codec_used

    padded = np.pad(y, (0, max(0, round(rate * 0.4) - len(y))))
    with np.errstate(divide="ignore", invalid="ignore"):
        before = float(pyln.Meter(rate).integrated_loudness(padded))
    gain = min(24.0, target_lufs - before) if (
        np.isfinite(before) and before > -55.0
    ) else 0.0
    size = rate // 1000
    peaks = np.maximum.reduceat(np.abs(y), np.arange(0, len(y), size))
    ceiling = 10.0 ** (-1.35 / 20.0)
    out = y
    for _ in range(3):
        factor = 10.0 ** (gain / 20.0)
        trim = np.minimum(
            0.0,
            20.0 * np.log10(ceiling / np.maximum(peaks * factor, 1e-9)),
        )
        if trim.min() < 0.0:
            held = ndimage.minimum_filter1d(trim, 45, origin=10, mode="nearest")
            smooth = ndimage.gaussian_filter1d(
                held, 4, truncate=2.5, mode="nearest"
            )
            env = np.interp(
                np.arange(len(y)) / size,
                np.arange(len(smooth)),
                smooth,
            )
            out = y * (10.0 ** ((gain + env) / 20.0))
        else:
            out = y * factor
        out_pad = np.pad(out, (0, max(0, round(rate * 0.4) - len(out))))
        with np.errstate(divide="ignore", invalid="ignore"):
            after = float(pyln.Meter(rate).integrated_loudness(out_pad))
        if (
            not np.isfinite(after)
            or not np.isfinite(before)
            or before <= -55.0
            or gain >= 24.0
            or (target_lufs - after) < 0.06
        ):
            break
        gain = min(24.0, gain + target_lufs - after)
    peak = float(np.max(np.abs(out)))
    if peak > ceiling:
        out = out * (ceiling / peak)
    return out.astype(np.float32)


def score_candidates(
    candidates: List[Tuple[np.ndarray, np.ndarray, bool]],
    ref_feat: np.ndarray,
    sr: int = SAMPLE_RATE,
) -> int:
    """Rank candidates by clarity, pauses, speaker match, pace, and clean stop."""
    if not candidates:
        raise ValueError("At least one candidate is required")
    if len(candidates) == 1:
        return 0

    if ref_feat.ndim == 1:
        ref_vec = ref_feat.astype(np.float32)
    else:
        ref_flat = ref_feat.reshape(-1, ref_feat.shape[-1]).astype(np.float32)
        ref_norms = np.linalg.norm(ref_flat, axis=1)
        ref_vec = ref_flat[ref_norms >= np.percentile(ref_norms, 25)].mean(axis=0)
    ref_vec = ref_vec / (np.linalg.norm(ref_vec) + 1e-8)

    sos_voice = signal.butter(3, [80.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    sos_mid = signal.butter(3, [150.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    win, hop, nfft = int(0.030 * sr), int(0.010 * sr), 4096
    lag_lo, lag_hi, fry_lag = int(sr / 400), int(sr / 65), int(sr / 79)

    clean_durs = [len(w) / sr for _, w, stopped in candidates if stopped]
    all_durs = [len(w) / sr for _, w, _ in candidates]
    med_dur = float(np.median(clean_durs if clean_durs else all_durs))

    best_idx, best_score = 0, -1e9
    for idx, (patches_np, wav, stopped) in enumerate(candidates):
        dur = len(wav) / sr
        if len(wav) < win * 4:
            continue

        band = signal.sosfilt(sos_voice, wav).astype(np.float32)
        n_f = (len(band) - win) // hop + 1
        strides = (band.strides[0] * hop, band.strides[0])
        frames = np.lib.stride_tricks.as_strided(
            band, shape=(n_f, win), strides=strides
        )
        frms = np.sqrt(np.mean(frames * frames, axis=1))
        p90 = float(np.percentile(frms, 90)) + 1e-8
        voiced = frames[frms > max(0.012, 0.25 * p90)]
        if len(voiced) >= 4:
            v = voiced - voiced.mean(axis=1, keepdims=True)
            spec = np.fft.rfft(v, n=nfft, axis=1)
            ac = np.fft.irfft(
                spec.real * spec.real + spec.imag * spec.imag, n=nfft, axis=1
            )
            e0 = ac[:, 0:1] + 1e-8
            r_win = ac[:, lag_lo:lag_hi] / e0
            peaks = r_win.max(axis=1)
            peak_lags = r_win.argmax(axis=1) + lag_lo
            hnr = float(np.median(peaks))
            fry_frac = float(np.mean(peak_lags > fry_lag))
        else:
            hnr, fry_frac = 0.0, 1.0

        mid = signal.sosfilt(sos_mid, wav).astype(np.float32)
        m_frames = np.lib.stride_tricks.as_strided(
            mid, shape=(n_f, win), strides=(mid.strides[0] * hop, mid.strides[0])
        )
        mrms = np.sqrt(np.mean(m_frames * m_frames, axis=1))
        inner = mrms[15:-15] if len(mrms) > 40 else mrms
        mp90 = float(np.percentile(inner, 90)) + 1e-8
        quiet = inner[inner <= np.percentile(inner, 35)]
        bleed = float(np.percentile(quiet, 75)) / mp90 if len(quiet) else 0.0
        bleed_pen = max(0.0, bleed - 0.03)

        flat = patches_np.reshape(-1, patches_np.shape[-1]).astype(np.float32)
        norms = np.linalg.norm(flat, axis=1)
        active = flat[norms >= np.percentile(norms, 25)] if len(flat) > 4 else flat
        cand_vec = active.mean(axis=0)
        sim = float(np.dot(cand_vec, ref_vec) / (np.linalg.norm(cand_vec) + 1e-8))

        dur_dev = abs(dur - med_dur) / max(med_dur, 1.0)
        stop_pen = 0.0 if stopped else 3.5
        score = (
            2.6 * hnr
            - 2.2 * fry_frac
            - 3.5 * bleed_pen
            + 1.6 * sim
            - 2.2 * dur_dev
            - stop_pen
        )
        if score > best_score:
            best_score, best_idx = score, idx
    return best_idx
