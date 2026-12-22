"""PyTorch implementation of the Caramel 2 acoustic model.

The tensor contracts in this module follow the reference MLX implementation:
attention caches are ``[batch, kv_heads, sequence, head_dim]`` and transformer
inputs are ``[batch, sequence, hidden]``.  Checkpoint projection weights are
fused because the reference checkpoint stores separate Q/K/V and gate/up
projections while the inference modules use combined projections.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file


KVPast = Tuple[torch.Tensor, torch.Tensor]
KVCache = Tuple[List[torch.Tensor], List[torch.Tensor]]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE in float32 and restore the input projection dtype."""
    q_dtype, k_dtype = q.dtype, k.dtype
    qf, kf = q.float(), k.float()
    cos = cos.float()
    sin = sin.float()
    q_out = qf * cos + _rotate_half(qf) * sin
    k_out = kf * cos + _rotate_half(kf) * sin
    return q_out.to(q_dtype), k_out.to(k_dtype)


class RotaryTable(nn.Module):
    """Precomputed scaled RoPE table with the reference position scaling."""

    def __init__(
        self,
        head_dim: int,
        theta: float,
        max_pos: int,
        orig_max_pos: int,
        short_factor: Sequence[float],
        long_factor: Sequence[float],
        cache_len: int,
    ):
        super().__init__()
        if head_dim % 2:
            raise ValueError("RoPE head_dim must be even")
        scale = max_pos / orig_max_pos
        factor = math.sqrt(1.0 + math.log(scale) / math.log(orig_max_pos))
        inv_freq = 1.0 / (
            theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim)
        )
        ext = np.asarray(
            long_factor if max_pos > orig_max_pos else short_factor,
            dtype=np.float32,
        )
        if ext.size != head_dim // 2:
            raise ValueError("RoPE factor count does not match head_dim")
        freqs = (
            np.outer(np.arange(cache_len, dtype=np.float32), 1.0 / ext)
            * inv_freq
        )
        angles = np.concatenate([freqs, freqs], axis=-1)
        self.register_buffer(
            "cos", torch.from_numpy(np.cos(angles) * factor).float(), persistent=False
        )
        self.register_buffer(
            "sin", torch.from_numpy(np.sin(angles) * factor).float(), persistent=False
        )

    def slice(
        self, length: int, offset: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if offset < 0 or length < 0 or offset + length > self.cos.shape[0]:
            raise ValueError("Requested RoPE slice is outside the table")
        # [length, head_dim] -> [1, 1, length, head_dim]
        return (
            self.cos[offset : offset + length][None, None, :, :],
            self.sin[offset : offset + length][None, None, :, :],
        )

    def at(self, pos: int | torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pos_tensor = torch.as_tensor(pos, device=self.cos.device, dtype=torch.long)
        if pos_tensor.numel() != 1:
            raise ValueError("RotaryTable.at expects one position")
        pos_tensor = pos_tensor.reshape(())
        # [head_dim] -> [1, 1, 1, head_dim]
        return self.cos[pos_tensor][None, None, None, :], self.sin[pos_tensor][
            None, None, None, :
        ]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # PyTorch's native implementation uses float32 accumulation for
        # reduced-precision inputs on CUDA.  The fallback keeps CPU unit tests
        # usable with older PyTorch builds.
        if hasattr(F, "rms_norm"):
            try:
                return F.rms_norm(x, (self.weight.numel(),), self.weight, self.eps)
            except (NotImplementedError, RuntimeError):
                pass
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, hidden: int, heads: int, kv_heads: int, head_dim: int):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.q_dim = heads * head_dim
        self.kv_dim = kv_heads * head_dim
        self.scale = head_dim**-0.5
        if heads % kv_heads:
            raise ValueError("Attention heads must be divisible by KV heads")
        self.qkv_proj = nn.Linear(hidden, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, hidden, bias=False)

    def _project(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, length, _ = x.shape
        q, k, v = self.qkv_proj(x).split(
            [self.q_dim, self.kv_dim, self.kv_dim], dim=-1
        )
        q = q.reshape(batch, length, self.heads, self.head_dim).transpose(1, 2)
        k = k.reshape(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        return q, k, v

    def _attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        # Explicit repetition works on both CUDA and CPU and avoids relying on
        # the newer enable_gqa SDPA flag.
        repeats = self.heads // self.kv_heads
        if repeats != 1:
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=0.0, scale=self.scale
        )
        batch, _, length, _ = out.shape
        return out.transpose(1, 2).reshape(batch, length, self.q_dim)

    @staticmethod
    def _causal_mask(
        query_length: int, key_length: int, past_length: int, device: torch.device
    ) -> torch.Tensor:
        query_pos = past_length + torch.arange(query_length, device=device)
        key_pos = torch.arange(key_length, device=device)
        # Bottom-right alignment is important when a voice prefix is present.
        return (key_pos[None, :] <= query_pos[:, None])[None, None, :, :]

    def forward(
        self,
        x: torch.Tensor,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]],
        causal: bool,
        past_kv: Optional[KVPast] = None,
    ) -> Tuple[torch.Tensor, KVPast]:
        batch, length, _ = x.shape
        q, k, v = self._project(x)
        if rope is not None:
            q, k = _apply_rope(q, k, *rope)
        past_length = 0
        if past_kv is not None:
            past_length = past_kv[0].shape[2]
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        mask = None
        if causal and (length > 1 or past_kv is not None):
            mask = self._causal_mask(length, k.shape[2], past_length, x.device)
        out = self._attend(q, k, v, mask)
        return self.o_proj(out), (k, v)

    def step(
        self,
        x: torch.Tensor,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]],
        kc: torch.Tensor,
        vc: torch.Tensor,
        pos: int | torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Write one token into a preallocated cache and attend to valid history."""
        q, k, v = self._project(x)
        if rope is not None:
            q, k = _apply_rope(q, k, *rope)
        pos_int = int(pos.item()) if torch.is_tensor(pos) else int(pos)
        if pos_int < 0 or pos_int >= kc.shape[2]:
            raise ValueError("Cache position is outside the allocated cache")
        # The reference uses where() to replace just the current position.  The
        # caches are owned by the inference loop, so an in-place write is the
        # equivalent and avoids copying an entire cache at every layer/step.
        kc[:, :, pos_int, :] = k[:, :, 0, :]
        vc[:, :, pos_int, :] = v[:, :, 0, :]
        out = self._attend(q, kc, vc, mask)
        return self.o_proj(out), kc, vc


class SwiGLU(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.intermediate = intermediate
        self.gate_up_proj = nn.Linear(hidden, 2 * intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(x).split([self.intermediate, self.intermediate], dim=-1)
        return self.down_proj(F.silu(gate) * up)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        hidden: int,
        intermediate: int,
        heads: int,
        kv_heads: int,
        head_dim: int,
        eps: float,
    ):
        super().__init__()
        self.self_attn = Attention(hidden, heads, kv_heads, head_dim)
        self.mlp = SwiGLU(hidden, intermediate)
        self.input_layernorm = RMSNorm(hidden, eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps)

    def forward(
        self,
        x: torch.Tensor,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]],
        causal: bool,
        past_kv: Optional[KVPast] = None,
    ) -> Tuple[torch.Tensor, KVPast]:
        h, kv = self.self_attn(self.input_layernorm(x), rope, causal, past_kv)
        x = x + h
        return x + self.mlp(self.post_attention_layernorm(x)), kv

    def step(
        self,
        x: torch.Tensor,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]],
        kc: torch.Tensor,
        vc: torch.Tensor,
        pos: int | torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h, kc, vc = self.self_attn.step(
            self.input_layernorm(x), rope, kc, vc, pos, mask
        )
        x = x + h
        return x + self.mlp(self.post_attention_layernorm(x)), kc, vc


class TransformerStack(nn.Module):
    def __init__(
        self,
        hidden: int,
        intermediate: int,
        layers: int,
        heads: int,
        kv_heads: int,
        head_dim: int,
        eps: float,
        vocab_size: int = 0,
        rope: Optional[RotaryTable] = None,
    ):
        super().__init__()
        if vocab_size > 0:
            self.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(hidden, intermediate, heads, kv_heads, head_dim, eps)
                for _ in range(layers)
            ]
        )
        self.norm = RMSNorm(hidden, eps)
        self._rope = rope

    def forward(
        self,
        x: torch.Tensor,
        causal: bool = True,
        past_kvs: Optional[KVCache] = None,
        pos_offset: int = 0,
    ) -> Tuple[torch.Tensor, List[KVPast]]:
        rope = self._rope.slice(x.shape[1], pos_offset) if self._rope is not None else None
        kvs: List[KVPast] = []
        for i, layer in enumerate(self.layers):
            past = (
                (past_kvs[0][i], past_kvs[1][i])
                if past_kvs is not None
                else None
            )
            x, kv = layer(x, rope, causal, past)
            kvs.append(kv)
        return self.norm(x), kvs

    def step(
        self,
        x: torch.Tensor,
        kcs: List[torch.Tensor],
        vcs: List[torch.Tensor],
        pos: int | torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        rope = self._rope.at(pos) if self._rope is not None else None
        nks, nvs = [], []
        for i, layer in enumerate(self.layers):
            x, kc, vc = layer.step(x, rope, kcs[i], vcs[i], pos, mask)
            nks.append(kc)
            nvs.append(vc)
        return self.norm(x), nks, nvs


class BottleneckQuantizer(nn.Module):
    def __init__(self, dim: int, latent_dim: int, scale: int):
        super().__init__()
        self.scale = float(scale)
        self.in_proj = nn.Linear(dim, latent_dim, bias=True)
        self.out_proj = nn.Linear(latent_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.in_proj(x))
        return self.out_proj(torch.round(h * self.scale) / self.scale)


class PatchEncoder(nn.Module):
    def __init__(
        self, cfg: dict, kv_heads: int, eps: float, rope: RotaryTable, feat_dim: int
    ):
        super().__init__()
        h = cfg["hidden_size"]
        # MLX treats array attributes as parameters; the checkpoint contains
        # this tensor, so it must remain a persistent PyTorch parameter too.
        self.special_token = nn.Parameter(torch.zeros(1, 1, 1, h, dtype=torch.bfloat16))
        self.in_proj = nn.Linear(feat_dim, h, bias=True)
        self.encoder = TransformerStack(
            h,
            cfg["intermediate_size"],
            cfg["num_layers"],
            cfg["num_heads"],
            kv_heads,
            cfg["head_dim"],
            eps,
            rope=rope,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, patches, patch_size, _ = x.shape
        h = self.in_proj(x)
        cls = self.special_token.to(h.dtype).expand(batch, patches, 1, h.shape[-1])
        out, _ = self.encoder(
            torch.cat((cls, h), dim=2).reshape(batch * patches, patch_size + 1, h.shape[-1]),
            causal=False,
        )
        return out[:, 0, :].reshape(batch, patches, -1)


class TimeMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(dim, dim, bias=True)
        self.linear_2 = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.silu(self.linear_1(x)))


class FlowEstimator(nn.Module):
    def __init__(
        self, cfg: dict, kv_heads: int, eps: float, rope: RotaryTable, feat_dim: int
    ):
        super().__init__()
        h = cfg["hidden_size"]
        self.hidden = h
        self.in_proj = nn.Linear(feat_dim, h, bias=True)
        self.cond_proj = nn.Linear(feat_dim, h, bias=True)
        self.out_proj = nn.Linear(h, feat_dim, bias=True)
        self.time_mlp = TimeMLP(h)
        self.delta_time_mlp = TimeMLP(h)
        self.decoder = TransformerStack(
            h,
            cfg["intermediate_size"],
            cfg["num_layers"],
            cfg["num_heads"],
            kv_heads,
            cfg["head_dim"],
            eps,
            rope=rope,
        )

    def _sin_emb(self, val: float) -> torch.Tensor:
        half = self.hidden // 2
        freq = np.exp(
            np.arange(half, dtype=np.float32)
            * -(math.log(10000.0) / (half - 1))
        )
        ang = 1000.0 * float(val) * freq
        values = np.concatenate([np.sin(ang), np.cos(ang)])[None, :]
        return torch.as_tensor(
            values,
            device=self.in_proj.weight.device,
            dtype=self.in_proj.weight.dtype,
        )

    def time_table(self, t_span: np.ndarray) -> torch.Tensor:
        dt0 = self.delta_time_mlp(self._sin_emb(0.0))
        table = torch.stack(
            [self.time_mlp(self._sin_emb(float(t))) + dt0 for t in t_span[:-1]],
            dim=0,
        )
        return table[:, :, None, :]

    def velocity(
        self,
        x: torch.Tensor,
        both_mu: torch.Tensor,
        t_emb: torch.Tensor,
        both_cond: torch.Tensor,
    ) -> torch.Tensor:
        xp = self.in_proj(x)
        t_emb = t_emb.expand(both_mu.shape[0], 1, self.hidden)
        seq = torch.cat(
            (both_mu, t_emb, both_cond, torch.cat((xp, xp), dim=0)), dim=1
        )
        hidden, _ = self.decoder(seq, causal=False)
        start = both_cond.shape[1] + both_mu.shape[1] + 1
        return self.out_proj(hidden[:, start:, :])


class CaramelAcousticModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        b = cfg["backbone"]
        lm_rope = RotaryTable(
            b["head_dim"],
            b["rope_theta"],
            b["max_pos"],
            b["rope_orig_max_pos"],
            b["rope_short_factor"],
            b["rope_long_factor"],
            cfg["max_length"],
        )
        local_rope = RotaryTable(
            cfg["flow"]["head_dim"],
            b["rope_theta"],
            b["max_pos"],
            b["rope_orig_max_pos"],
            b["rope_short_factor"],
            b["rope_long_factor"],
            64,
        )
        self.base_lm = TransformerStack(
            b["hidden_size"],
            b["intermediate_size"],
            b["num_layers"],
            b["num_heads"],
            b["num_kv_heads"],
            b["head_dim"],
            b["rms_eps"],
            vocab_size=b["vocab_size"],
            rope=lm_rope,
        )
        self.residual_lm = TransformerStack(
            b["hidden_size"],
            b["intermediate_size"],
            b["residual_layers"],
            b["num_heads"],
            b["num_kv_heads"],
            b["head_dim"],
            b["rms_eps"],
            rope=None if b["residual_no_rope"] else lm_rope,
        )
        self.feat_encoder = PatchEncoder(
            cfg["encoder"], b["num_kv_heads"], b["rms_eps"], local_rope, cfg["feat_dim"]
        )
        self.estimator = FlowEstimator(
            cfg["flow"], b["num_kv_heads"], b["rms_eps"], local_rope, cfg["feat_dim"]
        )
        self.fsq_layer = BottleneckQuantizer(
            b["hidden_size"], cfg["fsq_dim"], cfg["fsq_scale"]
        )
        self.enc_to_lm_proj = nn.Linear(
            cfg["encoder"]["hidden_size"], b["hidden_size"], bias=True
        )
        self.lm_to_dit_proj = nn.Linear(
            b["hidden_size"], cfg["flow"]["hidden_size"], bias=True
        )
        self.res_to_dit_proj = nn.Linear(
            b["hidden_size"], cfg["flow"]["hidden_size"], bias=True
        )
        self.fusion_concat_proj = nn.Linear(
            b["hidden_size"] * 2, b["hidden_size"], bias=True
        )
        self.stop_proj = nn.Linear(b["hidden_size"], b["hidden_size"], bias=True)
        self.stop_head = nn.Linear(b["hidden_size"], 2, bias=False)

    def load_checkpoint(self, path: str | Path) -> None:
        raw = load_file(str(path), device="cpu")
        # The published local checkpoint stores the estimator below
        # ``feat_decoder.estimator.`` while this module is named ``estimator``.
        # Removing only ``feat_decoder.`` preserves that module name and gives
        # an exact strict key match.  The longer strip is retained as the
        # default API for checkpoints laid out like the reference snippet.
        prefix = "feat_decoder.estimator."
        if any(k.startswith("feat_decoder.estimator.") for k in raw) and not any(
            k.startswith("feat_decoder.estimator.estimator.") for k in raw
        ):
            prefix = "feat_decoder."
        fused = rename_and_fuse_checkpoint(raw, estimator_prefix=prefix)
        # assign=True prevents an unnecessary FP32 copy of the 1.1B parameter
        # model while preserving the checkpoint's BF16 tensors.
        self.load_state_dict(fused, strict=True, assign=True)
        for parameter in self.parameters():
            if parameter.dtype != torch.bfloat16:
                parameter.data = parameter.data.to(torch.bfloat16)


def rename_and_fuse_checkpoint(
    raw: Dict[str, torch.Tensor], estimator_prefix: str = "feat_decoder.estimator."
) -> Dict[str, torch.Tensor]:
    """Rename estimator keys and fuse the reference checkpoint projections.

    ``estimator_prefix`` defaults to the literal reference snippet.  The
    checkpoint loader selects ``feat_decoder.`` for the published layout so
    that the resulting keys retain the ``estimator.`` module prefix.
    """
    renamed = {
        (k[len(estimator_prefix) :] if k.startswith(estimator_prefix) else k): v.to(
            dtype=torch.bfloat16
        )
        for k, v in raw.items()
    }
    fused: Dict[str, torch.Tensor] = {}
    consumed = set()
    for key in list(renamed.keys()):
        if key in consumed:
            continue
        if key.endswith(".self_attn.q_proj.weight"):
            pre = key[: -len("q_proj.weight")]
            qk = pre + "q_proj.weight"
            kk = pre + "k_proj.weight"
            vk = pre + "v_proj.weight"
            try:
                fused[pre + "qkv_proj.weight"] = torch.cat(
                    (renamed[qk], renamed[kk], renamed[vk]), dim=0
                )
            except KeyError as exc:
                raise ValueError(f"Incomplete Q/K/V projection group for {pre}") from exc
            consumed.update((qk, kk, vk))
        elif key.endswith(".mlp.gate_proj.weight"):
            pre = key[: -len("gate_proj.weight")]
            gk = pre + "gate_proj.weight"
            uk = pre + "up_proj.weight"
            try:
                fused[pre + "gate_up_proj.weight"] = torch.cat(
                    (renamed[gk], renamed[uk]), dim=0
                )
            except KeyError as exc:
                raise ValueError(f"Incomplete gate/up projection group for {pre}") from exc
            consumed.update((gk, uk))
        elif not key.endswith(
            (
                ".self_attn.k_proj.weight",
                ".self_attn.v_proj.weight",
                ".mlp.up_proj.weight",
            )
        ):
            fused[key] = renamed[key]
    return fused
