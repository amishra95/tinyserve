"""Embeddings: token vectors, rotary positions, and pooled text vectors."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class TokenEmbedding(nn.Embedding):
    """Token id -> vector. The same matrix is reused as the output projection."""

    def __init__(self, vocab_size: int, dim: int):
        super().__init__(vocab_size, dim)
        nn.init.normal_(self.weight, std=0.02)

    def unembed(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight)


class RotaryEmbedding(nn.Module):
    """RoPE: rotate query/key pairs by an angle proportional to their position.

    The dot product of two rotated vectors depends only on their distance, and nothing
    about position is stored in the values. Cached keys therefore stay valid for good.
    """

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10_000.0):
        super().__init__()
        freqs = base ** (-torch.arange(0, head_dim, 2).float() / head_dim)
        angles = torch.outer(torch.arange(max_seq_len).float(), freqs)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: Tensor, positions: Tensor) -> Tensor:
        """x: [batch, time, heads, head_dim]; positions: [batch, time]."""
        cos = self.cos[positions].unsqueeze(2)
        sin = self.sin[positions].unsqueeze(2)
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)


@torch.inference_mode()
def embed_text(model, ids: list[int]) -> Tensor:
    """One unit-length vector per text: the mean of the final hidden states."""
    ids = ids[-model.cfg.max_seq_len :]
    hidden = model.hidden(torch.tensor([ids], device=model.device))
    return F.normalize(hidden[0].mean(0), dim=0)
