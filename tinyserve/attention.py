"""Attention: grouped-query attention with an explicit and a fused implementation."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .embeddings import RotaryEmbedding


def manual_attention(q: Tensor, k: Tensor, v: Tensor, mask: Tensor) -> Tensor:
    """softmax(QK^T / sqrt(d)) V, written out. mask is True where attention is allowed."""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    return scores.masked_fill(~mask, float("-inf")).softmax(-1) @ v


class GroupedQueryAttention(nn.Module):
    """Several query heads share one key/value head.

    With n_kv_heads < n_heads the KV cache shrinks by n_heads / n_kv_heads.
    n_kv_heads == n_heads is standard multi-head attention; 1 is multi-query attention.
    """

    def __init__(self, dim: int, n_heads: int, n_kv_heads: int):
        super().__init__()
        if dim % n_heads or n_heads % n_kv_heads:
            raise ValueError("need dim % n_heads == 0 and n_heads % n_kv_heads == 0")
        self.n_heads, self.n_kv_heads, self.head_dim = n_heads, n_kv_heads, dim // n_heads
        self.q = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.kv = nn.Linear(dim, 2 * n_kv_heads * self.head_dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.fused = True  # False selects manual_attention

    def forward(
        self, x: Tensor, positions: Tensor, rope: RotaryEmbedding, mask: Tensor, layer_cache=None
    ) -> Tensor:
        B, T, _ = x.shape
        q = rope(self.q(x).view(B, T, self.n_heads, self.head_dim), positions)
        k, v = self.kv(x).view(B, T, 2, self.n_kv_heads, self.head_dim).unbind(2)
        k = rope(k, positions)
        if layer_cache is not None:
            # Store the new keys/values and read back the whole context.
            k, v = layer_cache(k, v)

        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        repeat = self.n_heads // self.n_kv_heads
        k, v = k.repeat_interleave(repeat, dim=1), v.repeat_interleave(repeat, dim=1)
        if self.fused:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            y = manual_attention(q, k, v, mask)
        return self.out(y.transpose(1, 2).reshape(B, T, -1))


def causal_mask(length: int, device: torch.device) -> Tensor:
    return torch.ones(length, length, dtype=torch.bool, device=device).tril()[None, None]
