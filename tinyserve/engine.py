"""Continuous batching: requests join and leave the running batch at every step."""

from __future__ import annotations

import itertools
import time
from collections import deque
from dataclasses import dataclass, field

import torch

from .kv_cache import PagedKVCache, SequenceCache
from .memory import OutOfBlocks
from .model import Transformer
from .sampling import SamplingParams, sample


@dataclass(eq=False)
class Request:
    id: int
    prompt: list[int]
    params: SamplingParams
    output: list[int] = field(default_factory=list)
    seq: SequenceCache | None = None
    generator: torch.Generator | None = None
    cached_tokens: int = 0  # prompt tokens served from the prefix cache on first admission
    preemptions: int = 0
    submitted: float = 0.0
    first_token: float = 0.0
    finished: float = 0.0

    @property
    def tokens(self) -> list[int]:
        return self.prompt + self.output

    @property
    def done(self) -> bool:
        return len(self.output) >= self.params.max_tokens


class Engine:
    """Each step decodes one token for every running request, then spends what is left of
    the token budget on prompts. The budget bounds how long a large prompt can delay
    requests that are already streaming; prompts that do not fit are read in chunks.

    continuous=False gives static batching: a new batch starts only when the previous one
    has completely finished. It exists as a baseline.
    """

    def __init__(
        self,
        model: Transformer,
        num_blocks: int,
        block_size: int = 16,
        max_batch: int = 16,
        max_step_tokens: int = 256,
        prefix_caching: bool = True,
        continuous: bool = True,
    ):
        if max_step_tokens <= max_batch:
            raise ValueError("max_step_tokens must exceed max_batch, or prompts would starve")
        self.model = model
        self.cache = PagedKVCache(
            model.cfg, num_blocks, block_size, model.device, model.dtype, prefix_caching
        )
        self.max_batch, self.max_step_tokens = max_batch, max_step_tokens
        self.continuous = continuous
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []  # in order of admission
        self._ids = itertools.count()
        self.steps = self.preemptions = 0

    # ---- public API -------------------------------------------------------------

    def submit(self, prompt: list[int], params: SamplingParams | None = None) -> Request:
        params = params or SamplingParams()
        total = len(prompt) + params.max_tokens
        capacity = self.cache.allocator.num_blocks * self.cache.block_size
        if not prompt:
            raise ValueError("the prompt is empty")
        if total > min(self.model.cfg.max_seq_len, capacity):
            raise ValueError(
                f"prompt + max_tokens is {total}; the limit is {min(self.model.cfg.max_seq_len, capacity)}"
            )
        request = Request(next(self._ids), list(prompt), params, submitted=time.perf_counter())
        request.generator = params.generator(self.model.device)
        self.waiting.append(request)
        return request

    def cancel(self, request: Request) -> None:
        if request in self.running:
            self.running.remove(request)
            self.cache.free(request.seq)
        elif request in self.waiting:
            self.waiting.remove(request)

    @property
    def busy(self) -> bool:
        return bool(self.waiting or self.running)

    def generate(self, prompts: list[list[int]], params: SamplingParams | None = None):
        requests = [self.submit(p, params) for p in prompts]
        while self.busy:
            self.step()
        return requests

    # ---- scheduling -------------------------------------------------------------

    @torch.inference_mode()
    def step(self) -> list[Request]:
        """Run one iteration and return the requests that finished in it."""
        self.steps += 1
        finished = []
        # A request with one uncached token is decoding; with more, it is reading a prompt.
        decoding = [r for r in self.running if len(r.tokens) - len(r.seq) == 1]
        batch = []
        for r in decoding:
            if r in self.running and self._reserve(r, 1):
                batch.append((r, r.tokens[-1:]))
        # Reserving for a later request may have preempted an earlier entry.
        batch = [(r, new) for r, new in batch if r in self.running]
        finished += self._forward(batch)

        budget = self.max_step_tokens - len(batch)
        finished += self._forward(self._schedule_prompts(budget))
        return finished

    def _schedule_prompts(self, budget: int) -> list[tuple[Request, list[int]]]:
        batch = []

        def add(r: Request) -> bool:
            nonlocal budget
            start = len(r.seq)
            new = r.tokens[start : start + budget]
            try:
                self.cache.reserve(r.seq, len(new))
            except OutOfBlocks:
                return False
            batch.append((r, new))
            budget -= len(new)
            return True

        for r in self.running:
            if budget > 0 and len(r.tokens) - len(r.seq) > 1:
                add(r)

        may_admit = self.continuous or not self.running
        while may_admit and self.waiting and budget > 0 and len(self.running) < self.max_batch:
            r = self.waiting[0]
            r.seq = self.cache.start(r.tokens)
            if not r.output and not r.preemptions:
                r.cached_tokens = len(r.seq)
            if not add(r):
                self.cache.free(r.seq)
                break
            self.running.append(self.waiting.popleft())

        if not batch and self.running and all(len(r.tokens) - len(r.seq) > 1 for r in self.running):
            # Several half-read prompts hold every block and none can proceed.
            self._preempt(self.running[-1])
        return batch

    def _reserve(self, r: Request, n: int) -> bool:
        """Reserve blocks, evicting the newest requests if the pool is full."""
        while True:
            try:
                self.cache.reserve(r.seq, n)
                return True
            except OutOfBlocks:
                victim = self.running[-1]
                self._preempt(victim)
                if victim is r:
                    return False

    def _preempt(self, r: Request) -> None:
        """Drop a request's cache and requeue it. Its tokens are kept and re-read later."""
        self.cache.free(r.seq)
        self.running.remove(r)
        self.waiting.appendleft(r)
        r.preemptions += 1
        self.preemptions += 1

    def _forward(self, batch: list[tuple[Request, list[int]]]) -> list[Request]:
        if not batch:
            return []
        new = [n for _, n in batch]
        tokens, view = self.cache.view([r.seq for r, _ in batch], new)
        last = torch.tensor([len(n) - 1 for n in new], device=self.model.device)
        logits = self.model(tokens, view, last)
        greedy = logits.argmax(-1).tolist()  # one device sync for the whole batch

        finished = []
        for i, (r, n) in enumerate(batch):
            self.cache.commit(r.seq, n)
            if len(r.seq) < len(r.tokens):
                continue  # more of the prompt is still to be read
            if r.params.temperature == 0:
                r.output.append(greedy[i])
            else:
                r.output.append(sample(logits[i], r.params, r.generator))
            now = time.perf_counter()
            r.first_token = r.first_token or now
            if r.done:
                r.finished = now
                self.running.remove(r)
                self.cache.free(r.seq)
                finished.append(r)
        return finished
