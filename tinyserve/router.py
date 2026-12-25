"""Model routing: send easy prompts to the small model and hard ones to the large one.

The small model reads the prompt, and its average uncertainty (entropy) over the prompt's
last tokens is the difficulty score. Prompts above a threshold go to the large model. The
threshold is calibrated on sample prompts to hit a chosen share of large-model traffic.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .engine import Engine, Request
from .model import Transformer
from .sampling import SamplingParams


@torch.inference_mode()
def difficulty(model: Transformer, prompt: list[int], window: int = 32) -> float:
    """Mean next-token entropy, in nats, over the last window positions."""
    ids = prompt[-model.cfg.max_seq_len :]
    logp = model(torch.tensor([ids], device=model.device))[0, -window:].log_softmax(-1)
    return float(-(logp.exp() * logp).sum(-1).mean())


def calibrate(scores: list[float], large_share: float) -> float:
    """The threshold that sends about large_share of traffic like this to the large model."""
    if not 0 <= large_share <= 1:
        raise ValueError("large_share must be between 0 and 1")
    if large_share == 0:
        return float("inf")
    if large_share == 1:
        return float("-inf")
    return float(torch.tensor(scores).quantile(1 - large_share))


@dataclass
class Route:
    model: str
    score: float | None
    reason: str


class Router:
    def __init__(self, small: Engine, large: Engine, threshold: float):
        self.engines = {"small": small, "large": large}
        self.threshold = threshold

    def route(self, prompt: list[int]) -> Route:
        score = difficulty(self.engines["small"].model, prompt)
        choice = "large" if score > self.threshold else "small"
        other = "small" if choice == "large" else "large"
        # Spill over when the preferred engine has a queue and the other one is idle.
        if self.engines[choice].waiting and not self.engines[other].busy:
            return Route(other, score, f"{choice} engine has a queue")
        sign = ">" if choice == "large" else "<="
        return Route(choice, score, f"entropy {score:.2f} {sign} {self.threshold:.2f}")

    def submit(self, prompt: list[int], params: SamplingParams, model: str = "auto") -> tuple[Route, Request]:
        if not prompt:
            raise ValueError("the prompt is empty")
        if model == "auto":
            route = self.route(prompt)
        elif model in self.engines:
            route = Route(model, None, "requested by the caller")
        else:
            raise ValueError(f"unknown model {model!r}; use auto, small or large")
        return route, self.engines[route.model].submit(prompt, params)

    def step(self) -> list[Request]:
        return [r for e in self.engines.values() if e.busy for r in e.step()]

    @property
    def busy(self) -> bool:
        return any(e.busy for e in self.engines.values())
