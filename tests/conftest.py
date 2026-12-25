import random

import pytest
import torch

from tinyserve.model import ModelConfig, Transformer


def build(seed: int, **overrides) -> Transformer:
    torch.manual_seed(seed)
    cfg = dict(vocab_size=97, dim=32, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=128)
    # float64 keeps rounding differences between batch shapes from flipping an argmax.
    return Transformer(ModelConfig(**{**cfg, **overrides})).double().eval()


@pytest.fixture(scope="session")
def model():
    return build(0)


@pytest.fixture(scope="session")
def draft():
    return build(1, dim=16, n_layers=1)


@pytest.fixture
def prompts():
    rng = random.Random(0)
    return [[rng.randrange(97) for _ in range(n)] for n in (3, 40, 17, 1, 25, 33, 8, 16)]


@torch.inference_mode()
def naive_greedy(model, prompt, n):
    """The reference: recompute everything for every token."""
    tokens = list(prompt)
    for _ in range(n):
        tokens.append(int(model(torch.tensor([tokens]))[0, -1].argmax()))
    return tokens[len(prompt) :]
