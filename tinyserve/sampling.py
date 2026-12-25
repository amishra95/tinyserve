"""Turning logits into tokens."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class SamplingParams:
    max_tokens: int = 64
    temperature: float = 0.0  # 0 is greedy
    top_k: int = 0  # 0 disables
    top_p: float = 1.0
    seed: int | None = None

    def __post_init__(self):
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if self.temperature < 0 or self.top_k < 0 or not 0 < self.top_p <= 1:
            raise ValueError("need temperature >= 0, top_k >= 0 and 0 < top_p <= 1")

    def generator(self, device) -> torch.Generator | None:
        if self.seed is None:
            return None
        return torch.Generator(device).manual_seed(self.seed)


def probabilities(logits: Tensor, p: SamplingParams) -> Tensor:
    """The distribution actually sampled from. Greedy is a one-hot distribution."""
    if p.temperature == 0:
        return torch.zeros_like(logits).scatter_(-1, logits.argmax(-1, keepdim=True), 1.0)
    logits = logits / p.temperature
    if p.top_k:
        kth = logits.topk(min(p.top_k, logits.size(-1)), dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = logits.softmax(-1)
    if p.top_p < 1:
        ordered, index = probs.sort(-1, descending=True)
        # Keep a token if the mass before it is still below top_p.
        ordered = ordered.masked_fill(ordered.cumsum(-1) - ordered >= p.top_p, 0.0)
        probs = torch.zeros_like(probs).scatter_(-1, index, ordered)
        probs = probs / probs.sum(-1, keepdim=True)
    return probs


def sample(logits: Tensor, p: SamplingParams, generator: torch.Generator | None = None) -> int:
    if p.temperature == 0:
        return int(logits.argmax())
    return int(torch.multinomial(probabilities(logits, p), 1, generator=generator))
