"""Caramel 2 neural vocoder ported from channels-last MLX convolutions."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file


def _snake(x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    s = torch.sin(a * x)
    return x + (1.0 / (a + 1e-9)) * (s * s)


def _cconv(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    pad: int,
    dil: int = 1,
    groups: int = 1,
) -> torch.Tensor:
    """Apply a causal convolution to an NLC tensor.

    ``w`` is already in PyTorch's ``[out, in/groups, kernel]`` layout.  MLX
    uses NLC inputs and ``[out, kernel, in/groups]`` weights, so the vocoder
    loader performs the one-time permutation instead of repeating it here.
    """
    if pad > 0:
        # NLC: pad the sequence dimension, not the channel dimension.
        x = F.pad(x, (0, 0, pad, 0))
    y = F.conv1d(
        x.transpose(1, 2),
        w,
        bias=b,
        stride=1,
        padding=0,
        dilation=dil,
        groups=groups,
    )
    return y.transpose(1, 2)


def _conv_weight(weight: torch.Tensor) -> torch.Tensor:
    # MLX Conv1d: [out, kernel, in/groups]
    return weight.permute(0, 2, 1).contiguous()


def _transpose_weight(weight: torch.Tensor) -> torch.Tensor:
    # MLX conv_transpose1d: [out, kernel, in]
    # PyTorch ConvTranspose1d: [in, out/groups, kernel]
    return weight.permute(2, 0, 1).contiguous()


class CaramelVocoder:
    def __init__(
        self,
        path: str | Path,
        rates: list[int],
        device: Optional[torch.device | str] = None,
        state_dict: Optional[Dict[str, torch.Tensor]] = None,
    ):
        self.rates = list(rates)
        raw = state_dict if state_dict is not None else load_file(str(path), device="cpu")
        if device is None:
            device = torch.device("cpu")
        self.device = torch.device(device)

        def tensor(key: str) -> torch.Tensor:
            return raw[key].to(device=self.device, dtype=torch.float32)

        self.in0_w = _conv_weight(tensor("in0.w"))
        self.in0_b = tensor("in0.b")
        self.in0_g = int(raw["in0.w"].shape[0])
        self.in1_w = _conv_weight(tensor("in1.w"))
        self.in1_b = tensor("in1.b")
        self.blocks = []
        for bi, stride in enumerate(self.rates):
            bp = f"b{bi}"
            pad = math.ceil(stride / 2)
            residuals = []
            for ri, dil in enumerate((1, 3, 9)):
                rp = f"{bp}.r{ri}"
                residuals.append(
                    (
                        tensor(f"{rp}.a0"),
                        _conv_weight(tensor(f"{rp}.w1")),
                        tensor(f"{rp}.b1"),
                        int(raw[f"{rp}.w1"].shape[0]),
                        dil,
                        6 * dil,
                        tensor(f"{rp}.a2"),
                        _conv_weight(tensor(f"{rp}.w3")),
                        tensor(f"{rp}.b3"),
                    )
                )
            self.blocks.append(
                {
                    "sr_s": tensor(f"{bp}.sr_scale"),
                    "sr_b": tensor(f"{bp}.sr_bias"),
                    "up_a": tensor(f"{bp}.up_a"),
                    "up_w": _transpose_weight(tensor(f"{bp}.up_w")),
                    "up_b": tensor(f"{bp}.up_b"),
                    "stride": int(stride),
                    "pad": pad,
                    "trim": pad * 2 - (int(stride) % 2),
                    "residuals": residuals,
                }
            )
        self.out_a = tensor("out.a")
        self.out_w = _conv_weight(tensor("out.w"))
        self.out_b = tensor("out.b")

    def decode(
        self, latents: torch.Tensor | np.ndarray, state: Optional[dict] = None
    ) -> np.ndarray:
        """Decode a full utterance or carry convolution history between chunks.

        Input is ``[batch, latent_steps, feature_channels]`` and output is a
        mono float32 NumPy array.  The stateful path mirrors the reference's
        left-history and transposed-convolution overlap rules.
        """
        if not torch.is_tensor(latents):
            latents = torch.as_tensor(np.asarray(latents), dtype=torch.float32)
        if latents.ndim != 3:
            raise ValueError("Vocoder latents must have shape [batch, steps, channels]")
        x = latents.to(device=self.device, dtype=torch.float32)

        def causal(
            key,
            value: torch.Tensor,
            w: torch.Tensor,
            b: torch.Tensor,
            pad: int,
            groups: int = 1,
            dil: int = 1,
        ) -> torch.Tensor:
            if state is not None:
                if key in state:
                    value = torch.cat((state[key].to(value.dtype), value), dim=1)
                elif pad > 0:
                    value = F.pad(value, (0, 0, pad, 0))
                if pad > 0:
                    state[key] = value[:, -pad:, :].clone()
                else:
                    state[key] = value[:, :0, :].clone()
                pad = 0
            return _cconv(value, w, b, pad=pad, dil=dil, groups=groups)

        x = causal("in", x, self.in0_w, self.in0_b, 6, groups=self.in0_g)
        x = _cconv(x, self.in1_w, self.in1_b, pad=0)
        for i, block in enumerate(self.blocks):
            x = _snake(x * block["sr_s"] + block["sr_b"], block["up_a"])
            x = F.conv_transpose1d(
                x.transpose(1, 2),
                block["up_w"],
                stride=block["stride"],
                padding=0,
            ).transpose(1, 2)
            trim = block["trim"]
            if state is not None and trim:
                # Accumulate the transposed-convolution overlap before bias or
                # the nonlinear residual layers, as in the reference.
                tail = x[:, -trim:, :]
                x = x[:, :-trim, :]
                if i in state:
                    previous = state[i].to(x.dtype)
                    x = torch.cat(
                        (x[:, :trim, :] + previous, x[:, trim:, :]), dim=1
                    )
                state[i] = tail
            elif trim:
                x = x[:, :-trim, :]
            x = x + block["up_b"]
            for j, (a0, w1, b1, groups, dil, pad, a2, w3, b3) in enumerate(
                block["residuals"]
            ):
                y = causal(
                    (i, j),
                    _snake(x, a0),
                    w1,
                    b1,
                    pad,
                    groups=groups,
                    dil=dil,
                )
                x = x + _cconv(_snake(y, a2), w3, b3, pad=0)
        x = torch.tanh(
            causal("out", _snake(x, self.out_a), self.out_w, self.out_b, 6)
        )
        return x[0, :, 0].detach().cpu().numpy().astype(np.float32)
