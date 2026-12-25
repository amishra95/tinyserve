"""Speculative decoding: a small model guesses, the large model checks in one pass."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .kv_cache import PagedKVCache, SequenceCache
from .model import Transformer
from .sampling import SamplingParams, probabilities


@dataclass
class SpecStats:
    proposed: int = 0
    accepted: int = 0
    target_calls: int = 0

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.proposed if self.proposed else 0.0


def verify(
    target: Tensor, draft: Tensor, proposed: list[int], generator: torch.Generator | None = None
) -> tuple[int, int]:
    """Return (number of accepted guesses, the next token).

    target: [k+1, vocab] and draft: [k, vocab] are probabilities. Guess x is kept with
    probability min(1, target[x] / draft[x]). On the first rejection the replacement is
    drawn from max(0, target - draft), renormalized. Together these make the output follow
    the target distribution exactly, however bad the draft is.
    """
    for i, x in enumerate(proposed):
        u = torch.rand((), generator=generator, device=target.device)
        if u * draft[i, x] >= target[i, x]:
            residual = (target[i] - draft[i]).clamp_min(0)
            return i, int(torch.multinomial(residual, 1, generator=generator))
    # Everything was accepted, so the extra target row gives a free token.
    return len(proposed), int(torch.multinomial(target[-1], 1, generator=generator))


class _Runner:
    """A model with its own single-sequence cache."""

    def __init__(self, model: Transformer, block_size: int = 16):
        self.model = model
        blocks = -(-model.cfg.max_seq_len // block_size)
        self.cache = PagedKVCache(
            model.cfg, blocks, block_size, model.device, model.dtype, prefix_caching=False
        )
        self.seq = SequenceCache()

    def feed(self, tokens: list[int], keep: int = 1) -> Tensor:
        """Run all uncached tokens and return logits for the last keep positions."""
        new = tokens[len(self.seq) :]
        self.cache.reserve(self.seq, len(new))
        ids, view = self.cache.view([self.seq], [new])
        hidden = self.model.hidden(ids, view)[0, -keep:]
        self.cache.commit(self.seq, new)
        return self.model.embed.unembed(hidden)

    def rollback(self, length: int) -> None:
        self.cache.truncate(self.seq, min(length, len(self.seq)))


class SpeculativeDecoder:
    def __init__(self, target: Transformer, draft: Transformer, k: int = 4):
        if target.cfg.vocab_size != draft.cfg.vocab_size:
            raise ValueError("target and draft must share a vocabulary")
        if k < 1:
            raise ValueError("k must be at least 1")
        self.target, self.draft, self.k = target, draft, k

    @torch.inference_mode()
    def generate(self, prompt: list[int], params: SamplingParams) -> tuple[list[int], SpecStats]:
        limit = min(self.target.cfg.max_seq_len, self.draft.cfg.max_seq_len)
        if not prompt or len(prompt) + params.max_tokens > limit:
            raise ValueError(f"need 1 <= prompt tokens and prompt + max_tokens <= {limit}")
        target, draft = _Runner(self.target), _Runner(self.draft)
        generator = params.generator(self.target.device)
        tokens, stats = list(prompt), SpecStats()
        end = len(prompt) + params.max_tokens

        while len(tokens) < end:
            # The check always yields one token of its own, so guess at most that many less.
            k = min(self.k, end - len(tokens) - 1)
            guesses, rows = [], []
            for _ in range(k):
                q = probabilities(draft.feed(tokens + guesses)[0], params)
                rows.append(q)
                guesses.append(int(torch.multinomial(q, 1, generator=generator)))
            p = probabilities(target.feed(tokens + guesses, keep=k + 1), params)
            accepted, following = verify(p, torch.stack(rows) if rows else p[:0], guesses, generator)
            tokens += guesses[:accepted] + [following]
            stats.proposed += k
            stats.accepted += accepted
            stats.target_calls += 1
            # Drop K/V of rejected guesses. The newest token has not been fed yet.
            target.rollback(len(tokens) - 1)
            draft.rollback(len(tokens) - 1)
        return tokens[len(prompt) :], stats
