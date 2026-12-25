"""Quantization: int8 per-channel and packed int4 per-group weights.

Weights are stored as integers and expanded to floats inside each layer call. That
shrinks memory. It does not make the arithmetic faster: that takes integer kernels
(e.g. VNNI on CPUs or custom CUDA kernels), which this project does not implement.
"""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def quantize_int8(w: Tensor) -> tuple[Tensor, Tensor]:
    """Symmetric, one scale per output channel (row)."""
    scale = (w.abs().amax(dim=1, keepdim=True) / 127).clamp_min(1e-8)
    return (w / scale).round().clamp(-127, 127).to(torch.int8), scale


def quantize_int4(w: Tensor, group: int) -> tuple[Tensor, Tensor]:
    """Symmetric, one scale per group of weights; two 4-bit values packed per byte."""
    if w.size(1) % group or group % 2:
        raise ValueError("group must be even and divide the input dimension")
    g = w.reshape(w.size(0), -1, group)
    scale = (g.abs().amax(dim=2, keepdim=True) / 7).clamp_min(1e-8)
    q = ((g / scale).round().clamp(-7, 7) + 8).to(torch.uint8)
    return q[..., ::2] | (q[..., 1::2] << 4), scale


def dequantize_int4(packed: Tensor, scale: Tensor) -> Tensor:
    q = torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten(-2)
    return ((q.to(scale.dtype) - 8) * scale).flatten(1)


class QuantizedLinear(nn.Module):
    def __init__(self, linear: nn.Linear, bits: int, group: int = 32):
        super().__init__()
        self.bits = bits
        w = linear.weight.detach()
        q, scale = quantize_int8(w) if bits == 8 else quantize_int4(w, group)
        self.register_buffer("q", q)
        self.register_buffer("scale", scale)

    def weight(self) -> Tensor:
        if self.bits == 8:
            return self.q.to(self.scale.dtype) * self.scale
        return dequantize_int4(self.q, self.scale)

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight())


def quantize_model(model: nn.Module, bits: int) -> nn.Module:
    """Return a copy with every nn.Linear quantized. Embeddings and norms stay float."""
    if bits not in (4, 8):
        raise ValueError("bits must be 4 or 8")
    model = copy.deepcopy(model)
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                setattr(module, name, QuantizedLinear(child, bits))
    return model
