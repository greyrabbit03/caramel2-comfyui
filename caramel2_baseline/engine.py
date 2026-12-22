"""High-level standalone Caramel 2 inference engine."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer
import soundfile as sf

from .audio import (
    SAMPLE_RATE,
    SCHEDULES,
    guidance_schedule,
    master_audio,
    score_candidates,
)
from .model import CaramelAcousticModel
from .vocoder import CaramelVocoder


BOS_ID = 1
AUDIO_START_ID = 101
PAUSE_TOKENS = {"<p:200>": 73442, "<p:500>": 73443, "<p:900>": 73444}
PAUSE_RE = re.compile("(" + "|".join(map(re.escape, PAUSE_TOKENS)) + ")")
VOICES = ("caramel-2-female", "caramel-2-male")
STYLES = {
    "normal": "",
    "thinking": "thoughtful and warm, speaking clearly with little pauses",
    "happy": "warm, smiling, cheerful tone",
    "excited": "joyful, warm and animated, speaking clearly at an easy pace",
    "serious": "serious, lower pitched, slow and restrained",
    "shout": "shouting loudly, projecting the voice over a long distance",
}


class CaramelTokenizer:
    def __init__(self, path: str | Path):
        self._tok = Tokenizer.from_file(str(path))

    def encode(self, text: str) -> List[int]:
        text = re.sub(r"\s+", " ", text.strip())
        if not text:
            raise ValueError("Input text cannot be empty.")
        ids = [BOS_ID]
        for chunk in PAUSE_RE.split(text):
            if chunk in PAUSE_TOKENS:
                ids.append(PAUSE_TOKENS[chunk])
            elif chunk.strip():
                ids.extend(self._tok.encode(chunk.strip(), add_special_tokens=False).ids)
        return ids


class CaramelEngine:
    def __init__(
        self,
        weights_dir: str | Path,
        device: Optional[torch.device | str] = None,
        compile_flow: bool = False,
    ):
        self.weights_dir = Path(weights_dir)
        required = (
            "config.json",
            "tokenizer.json",
            "model.safetensors",
            "vocoder.safetensors",
            "voices.safetensors",
        )
        missing = [name for name in required if not (self.weights_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(
                "Caramel 2 model directory is incomplete; missing: " + ", ".join(missing)
            )
        self.cfg = json.loads((self.weights_dir / "config.json").read_text())
        self.patch_size = int(self.cfg["patch_size"])
        self.feat_dim = int(self.cfg["feat_dim"])
        self.max_length = int(self.cfg["max_length"])
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")

        self.tokenizer = CaramelTokenizer(self.weights_dir / "tokenizer.json")
        raw_voices = load_file(str(self.weights_dir / "voices.safetensors"), device="cpu")
        self.voices: Dict[str, Dict[str, object]] = {}
        for voice in VOICES:
            if f"{voice}.bk" not in raw_voices:
                continue
            self.voices[voice] = {
                "bk": raw_voices[f"{voice}.bk"].to(
                    device=self.device, dtype=torch.bfloat16
                ),
                "bv": raw_voices[f"{voice}.bv"].to(
                    device=self.device, dtype=torch.bfloat16
                ),
                "rk": raw_voices[f"{voice}.rk"].to(
                    device=self.device, dtype=torch.bfloat16
                ),
                "rv": raw_voices[f"{voice}.rv"].to(
                    device=self.device, dtype=torch.bfloat16
                ),
                "vec": raw_voices[f"{voice}.vec"].float().cpu().numpy().astype(np.float32),
            }
        del raw_voices

        self.model = CaramelAcousticModel(self.cfg)
        self.model.load_checkpoint(self.weights_dir / "model.safetensors")
        self.model.to(self.device)
        self.model.eval()
        self.vocoder = CaramelVocoder(
            self.weights_dir / "vocoder.safetensors",
            self.cfg["vocoder_rates"],
            device=self.device,
        )
        self._sched_cache: Dict[
            Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]
        ] = {}
        self._flow_steps: Dict[int, object] = {}
        self.compile_flow = compile_flow
        self.last_generation: Dict[str, object] = {}

    def _get_schedule(
        self, n_steps: int, schedule: str = "cosine125_180"
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        key = (n_steps, schedule)
        if key not in self._sched_cache:
            t_span, weights_np, zero = guidance_schedule(n_steps, schedule)
            dts = torch.as_tensor(
                t_span[:-1] - t_span[1:], dtype=torch.float32, device=self.device
            )
            weights = torch.as_tensor(weights_np, dtype=torch.float32, device=self.device)
            t_embs = self.model.estimator.time_table(t_span)
            self._sched_cache[key] = (dts, weights, t_embs, zero)
        return self._sched_cache[key]

    def _make_noise(self, cap: int, batch_size: int, seed: int) -> torch.Tensor:
        noises = []
        for k in range(batch_size):
            generator = torch.Generator(device=self.device)
            generator.manual_seed(int(seed) + k)
            noise = torch.randn(
                (cap, 1, self.patch_size, self.feat_dim),
                generator=generator,
                device=self.device,
                dtype=torch.float32,
            )
            noises.append(noise.to(torch.bfloat16))
        if batch_size == 1:
            return noises[0]
        return torch.cat(noises, dim=1)

    def _prepare_prefix(
        self, text: str, voice: str, style: str, schedule: str
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Tuple[torch.Tensor, ...],
        int,
        int,
        int,
    ]:
        if voice not in self.voices:
            raise ValueError(f"Unknown voice {voice!r}. Choose from: {', '.join(VOICES)}")
        if style not in STYLES:
            raise ValueError(f"Unknown tone {style!r}. Choose from: {', '.join(STYLES)}")
        if schedule not in SCHEDULES:
            raise ValueError(f"Unknown schedule {schedule!r}. Choose from: {', '.join(SCHEDULES)}")

        prompt_text = f"({STYLES[style]}){text}" if STYLES[style] else text
        text_ids = self.tokenizer.encode(prompt_text) + [AUDIO_START_ID]
        v = self.voices[voice]
        ref_prefix_len = int(v["bk"].shape[3])
        prefix_len = ref_prefix_len + len(text_ids)
        cap = min(4096, 6 * (len(text_ids) - 1) + 10)
        cache_len = 512
        while cache_len < prefix_len + cap + 4:
            cache_len *= 2
        cache_len = min(cache_len, self.max_length)
        if cache_len <= prefix_len:
            raise ValueError("Text and voice prefix exceed the configured cache length")
        cap = min(cap, max(1, cache_len - prefix_len - 1))

        m = self.model
        tok = torch.tensor([text_ids], dtype=torch.long, device=self.device)
        text_emb = m.base_lm.embed_tokens(tok)
        enc_out, base_kvs = m.base_lm(
            text_emb,
            causal=True,
            past_kvs=(v["bk"], v["bv"]),
            pos_offset=ref_prefix_len,
        )
        lm_h = enc_out[:, -1, :]
        res_in = m.fusion_concat_proj(
            torch.cat((enc_out, torch.zeros_like(enc_out)), dim=-1)
        )
        res_out, res_kvs = m.residual_lm(
            res_in,
            causal=True,
            past_kvs=(v["rk"], v["rv"]),
            pos_offset=ref_prefix_len,
        )
        res_h = res_out[:, -1, :]

        pad = cache_len - prefix_len

        def pad_cache(kv: torch.Tensor) -> torch.Tensor:
            return F.pad(kv, (0, 0, 0, pad, 0, 0))

        caches = (
            *[pad_cache(kv[0]) for kv in base_kvs],
            *[pad_cache(kv[1]) for kv in base_kvs],
            *[pad_cache(kv[0]) for kv in res_kvs],
            *[pad_cache(kv[1]) for kv in res_kvs],
        )
        prefix_cond = torch.zeros(
            (1, self.patch_size, self.feat_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        return lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len

    def _get_flow_step(self, batch_size: int):
        if not self.compile_flow:
            return self._flow_step
        if batch_size not in self._flow_steps:
            self._flow_steps[batch_size] = torch.compile(self._flow_step, dynamic=False)
        return self._flow_steps[batch_size]

    def _flow_step(
        self,
        x: torch.Tensor,
        both_mu: torch.Tensor,
        t_emb: torch.Tensor,
        both_cond: torch.Tensor,
        w_s: torch.Tensor,
        dt_s: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        est = self.model.estimator
        b = batch_size
        vel = est.velocity(x, both_mu, t_emb, both_cond)
        pos_v, neg_v = vel[:b], vel[b:]
        pf, nf = pos_v.float().reshape(b, -1), neg_v.float().reshape(b, -1)
        scale = (torch.sum(pf * nf, dim=1, keepdim=True) / (
            torch.sum(nf * nf, dim=1, keepdim=True) + 1e-8
        ))
        base = neg_v * scale.reshape(b, 1, 1).to(pos_v.dtype)
        guided = base + (w_s * (pos_v - base).float()).to(pos_v.dtype)
        return x - dt_s.to(x.dtype) * guided

    def _ar_step(
        self,
        lm_h: torch.Tensor,
        pred_feat: torch.Tensor,
        pos: int | torch.Tensor,
        caches: Tuple[torch.Tensor, ...],
    ) -> Tuple[torch.Tensor, ...]:
        m = self.model
        nb, nr = len(m.base_lm.layers), len(m.residual_lm.layers)
        expected = 2 * (nb + nr)
        if len(caches) != expected:
            raise ValueError(f"Expected {expected} KV cache tensors, got {len(caches)}")
        bk = list(caches[:nb])
        bv = list(caches[nb : 2 * nb])
        rk = list(caches[2 * nb : 2 * nb + nr])
        rv = list(caches[2 * nb + nr :])
        stop = torch.argmax(m.stop_head(F.silu(m.stop_proj(lm_h))), dim=-1)
        emb = m.enc_to_lm_proj(m.feat_encoder(pred_feat[:, None, :, :]))
        pos_int = int(pos.item()) if torch.is_tensor(pos) else int(pos)
        cache_len = bk[0].shape[2]
        idx = torch.arange(cache_len, device=lm_h.device)
        mask = (idx <= pos_int).view(1, 1, 1, -1)
        nlm, nbk, nbv = m.base_lm.step(emb, bk, bv, pos_int, mask)
        nlm_q = m.fsq_layer(nlm)
        rin = m.fusion_concat_proj(torch.cat((nlm_q, emb), dim=-1))
        nres, nrk, nrv = m.residual_lm.step(rin, rk, rv, pos_int, mask)
        return (
            stop,
            nlm_q[:, 0, :],
            nres[:, 0, :],
            *nbk,
            *nbv,
            *nrk,
            *nrv,
        )

    def _patches(
        self,
        text: str,
        voice: str,
        seed: int,
        steps: int,
        style: str,
        schedule: str,
    ) -> Iterator[torch.Tensor]:
        (
            lm_h,
            res_h,
            prefix_cond,
            caches,
            prefix_len,
            cap,
            _,
        ) = self._prepare_prefix(text, voice, style, schedule)
        m = self.model
        dts, weights, t_embs, zero = self._get_schedule(steps, schedule)
        noise = self._make_noise(cap, 1, seed)
        for i in range(cap):
            mu = torch.cat(
                (m.lm_to_dit_proj(lm_h), m.res_to_dit_proj(res_h)), dim=-1
            ).reshape(1, 2, -1)
            both_mu = torch.cat((mu, torch.zeros_like(mu)), dim=0)
            cp = m.estimator.cond_proj(prefix_cond)
            both_cond = torch.cat((cp, cp), dim=0)
            x = noise[i]
            for j in range(zero, steps):
                x = self._get_flow_step(1)(
                    x, both_mu, t_embs[j], both_cond, weights[j], dts[j], 1
                )
            pred = x
            out = self._ar_step(lm_h, pred, prefix_len + i, caches)
            stop, lm_h, res_h = out[0], out[1], out[2]
            caches = out[3:]
            prefix_cond = pred
            yield pred
            if i > 2 and int(stop[0].item()) == 1:
                break

    def _patches_batch(
        self,
        text: str,
        voice: str,
        seed: int,
        steps: int,
        style: str,
        schedule: str,
        batch_size: int,
    ) -> List[Tuple[torch.Tensor, bool]]:
        b = max(1, min(4, int(batch_size)))
        if b == 1:
            sequence = list(
                self._patches(text, voice, seed, steps, style, schedule)
            )
            if not sequence:
                raise RuntimeError("Autoregressive generation produced no patches")
            # This is the reference's single-candidate return contract.
            return [(torch.cat(sequence, dim=1), True)]

        (
            lm_h,
            res_h,
            prefix_cond,
            caches,
            prefix_len,
            cap,
            _,
        ) = self._prepare_prefix(text, voice, style, schedule)
        m = self.model
        lm_h = lm_h.repeat((b, 1))
        res_h = res_h.repeat((b, 1))
        prefix_cond = prefix_cond.repeat((b, 1, 1))
        caches = tuple(cache.repeat((b, 1, 1, 1)) for cache in caches)
        noise = self._make_noise(cap, b, seed)
        dts, weights, t_embs, zero = self._get_schedule(steps, schedule)

        sequences: List[List[torch.Tensor]] = [[] for _ in range(b)]
        done = [False] * b
        finish_lens: List[int] = []
        runaway_cap = cap
        for i in range(cap):
            mu = torch.cat(
                (m.lm_to_dit_proj(lm_h), m.res_to_dit_proj(res_h)), dim=-1
            ).reshape(b, 2, -1)
            both_mu = torch.cat((mu, torch.zeros_like(mu)), dim=0)
            cp = m.estimator.cond_proj(prefix_cond)
            both_cond = torch.cat((cp, cp), dim=0)
            x = noise[i]
            for j in range(zero, steps):
                x = self._get_flow_step(b)(
                    x, both_mu, t_embs[j], both_cond, weights[j], dts[j], b
                )
            pred = x
            out = self._ar_step(lm_h, pred, prefix_len + i, caches)
            stop, lm_h, res_h = out[0], out[1], out[2]
            caches = out[3:]
            prefix_cond = pred
            stops = stop.tolist()
            for k in range(b):
                if not done[k]:
                    sequences[k].append(pred[k : k + 1])
                    if i > 2 and int(stops[k]) == 1:
                        done[k] = True
                        finish_lens.append(i + 1)
            if all(done):
                break
            if len(finish_lens) >= (b + 1) // 2:
                runaway_cap = min(
                    cap, int(np.median(finish_lens) * 1.35) + 4
                )
            if i + 1 >= runaway_cap:
                break

        result = []
        for k in range(b):
            if not sequences[k]:
                raise RuntimeError(f"Candidate {k} produced no acoustic patches")
            result.append((torch.cat(sequences[k], dim=1), done[k]))
        return result

    def stream(
        self, text: str, voice: str = VOICES[0]
    ) -> Iterator[np.ndarray]:
        """Yield contiguous mono samples without writing a file.

        The caller owns the inference context, matching ComfyUI's execution boundary.
        """
        state = {}
        pending = []
        for patch in self._patches(
            text, voice, 697, 7, "normal", "cosine125_180"
        ):
            pending.append(patch)
            if len(pending) == 2:
                yield self.vocoder.decode(torch.cat(pending, dim=1), state)
                pending.clear()
        if pending:
            yield self.vocoder.decode(pending[0], state)

    def synthesize(
        self,
        text: str,
        voice: str = "caramel-2-female",
        seed: int = 697,
        steps: int = 16,
        style: str = "normal",
        schedule: str = "cosine125_180",
        best_of: int = 4,
        master: bool = True,
        codec_condition: bool = True,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """Return mono float32 audio and generation metadata without writing a file."""
        if steps < 2:
            raise ValueError("steps must be at least 2.")
        raw_candidates = self._patches_batch(
            text, voice, seed, steps, style, schedule, best_of
        )
        decoded = []
        for patches, stopped in raw_candidates:
            wav = self.vocoder.decode(patches)
            decoded.append((patches.float().cpu().numpy(), wav, stopped))
        best_idx = score_candidates(decoded, self.voices[voice]["vec"], SAMPLE_RATE)
        wav = decoded[best_idx][1]
        if master:
            wav = master_audio(wav, SAMPLE_RATE, codec_condition=codec_condition)
        self.last_generation = {
            "best_candidate": best_idx,
            "candidate_count": len(decoded),
            "patch_shape": list(decoded[best_idx][0].shape),
            "stopped": bool(decoded[best_idx][2]),
            "mastered": bool(master),
            "codec_condition": bool(codec_condition) if master else False,
        }
        return wav, self.last_generation

    def generate(
        self,
        text: str,
        voice: str = "caramel-2-female",
        seed: int = 697,
        steps: int = 16,
        style: str = "normal",
        schedule: str = "cosine125_180",
        output: Optional[str | Path] = None,
        best_of: int = 4,
        master: bool = True,
        codec_condition: bool = True,
    ) -> Tuple[Path, float, float]:
        """Standalone WAV wrapper; callers own the inference context."""
        started = time.perf_counter()
        wav, _ = self.synthesize(
            text,
            voice=voice,
            seed=seed,
            steps=steps,
            style=style,
            schedule=schedule,
            best_of=best_of,
            master=master,
            codec_condition=codec_condition,
        )
        if output is None:
            out_dir = Path("generations")
            name = f"{voice}_{time.strftime('%Y%m%d_%H%M%S')}"
            out_path = out_dir / f"{name}.wav"
            take = 2
            while out_path.exists():
                out_path = out_dir / f"{name}_{take}.wav"
                take += 1
        else:
            out_path = Path(output)
            if out_path.suffix.lower() != ".wav":
                out_path = out_path.with_name(out_path.name + ".wav")
            if not out_path.is_absolute():
                out_path = Path.cwd() / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), wav, SAMPLE_RATE, subtype="PCM_24")
        elapsed = time.perf_counter() - started
        duration = len(wav) / SAMPLE_RATE
        return out_path, duration, elapsed
