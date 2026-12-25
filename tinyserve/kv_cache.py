"""KV caching: paged storage shared by all sequences, with prefix reuse.

Without a cache, producing token N re-reads all N-1 earlier tokens. With one, each step
feeds only the new token and looks up earlier keys/values.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from .memory import BlockAllocator, OutOfBlocks, block_bytes


@dataclass
class SequenceCache:
    """One sequence's page table: logical block i lives in physical block blocks[i]."""

    blocks: list[int] = field(default_factory=list)
    tokens: list[int] = field(default_factory=list)  # tokens whose K/V are stored
    keys: list[tuple] = field(default_factory=list)  # content keys of full blocks

    def __len__(self) -> int:
        return len(self.tokens)


class CacheView:
    """Index tensors for one forward pass over a batch of sequences."""

    def __init__(self, cache: PagedKVCache, positions, mask, write_mask, write_slots, read_slots):
        self.cache = cache
        self.positions = positions
        self.mask = mask
        self.write_mask = write_mask
        self.write_slots = write_slots
        self.read_slots = read_slots

    def layer(self, i: int):
        def update(k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
            K, V = self.cache.k[i], self.cache.v[i]
            K[self.write_slots] = k[self.write_mask]
            V[self.write_slots] = v[self.write_mask]
            return K[self.read_slots], V[self.read_slots]

        return update


class PagedKVCache:
    def __init__(
        self,
        cfg,
        num_blocks: int,
        block_size: int = 16,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        prefix_caching: bool = True,
    ):
        self.cfg, self.block_size, self.device = cfg, block_size, torch.device(device)
        self.prefix_caching = prefix_caching
        self.allocator = BlockAllocator(num_blocks)
        # A slot is one token position: block * block_size + offset.
        shape = (cfg.n_layers, num_blocks * block_size, cfg.n_kv_heads, cfg.head_dim)
        self.k = torch.zeros(shape, device=self.device, dtype=dtype)
        self.v = torch.zeros(shape, device=self.device, dtype=dtype)
        self.bytes = num_blocks * block_bytes(cfg, block_size, dtype)

    def _key(self, seq: SequenceCache, i: int, tokens: list[int]) -> tuple:
        # K/V depend on everything before them, so a key chains to the previous key.
        # Tuples compare by content, so a hash collision cannot mix up two prompts.
        parent = seq.keys[i - 1] if i else None
        return (parent, tuple(tokens[i * self.block_size : (i + 1) * self.block_size]))

    def start(self, prompt: list[int]) -> SequenceCache:
        """Open a sequence, reusing blocks that already hold a prefix of the prompt."""
        seq = SequenceCache()
        if self.prefix_caching:
            # Leave at least one token to run, since its logits are needed.
            for i in range((len(prompt) - 1) // self.block_size):
                key = self._key(seq, i, prompt)
                block = self.allocator.lookup(key)
                if block is None:
                    break
                seq.blocks.append(block)
                seq.keys.append(key)
                seq.tokens += key[1]
        return seq

    def blocks_needed(self, seq: SequenceCache, new_tokens: int) -> int:
        total = -(-(len(seq) + new_tokens) // self.block_size)
        return max(0, total - len(seq.blocks))

    def reserve(self, seq: SequenceCache, new_tokens: int) -> None:
        """Take the blocks needed for new_tokens more tokens: all of them or none."""
        need = self.blocks_needed(seq, new_tokens)
        if need > self.allocator.available:
            raise OutOfBlocks(f"need {need} blocks, {self.allocator.available} available")
        seq.blocks += [self.allocator.allocate() for _ in range(need)]

    def view(self, seqs: list[SequenceCache], new: list[list[int]]) -> tuple[Tensor, CacheView]:
        """Build the padded token batch and the view that maps it onto the pool."""
        bs = self.block_size
        T = max(len(n) for n in new)
        context = max(len(s) + len(n) for s, n in zip(seqs, new))
        tokens, positions, valid, slots, read = [], [], [], [], []
        for seq, n in zip(seqs, new):
            start, pad = len(seq), T - len(n)
            tokens.append(n + [0] * pad)
            positions.append(list(range(start, start + len(n))) + [0] * pad)
            valid.append([True] * len(n) + [False] * pad)
            table = [b * bs + o for b in seq.blocks for o in range(bs)][: start + len(n)]
            slots += table[start:]
            read.append(table + [0] * (context - len(table)))

        def tensor(x):
            return torch.tensor(x, device=self.device)

        pos = tensor(positions)
        # Position p may be read by a query at position q when p <= q. This also hides
        # the padding at the end of shorter rows.
        mask = torch.arange(context, device=self.device) <= pos[:, :, None]
        view = CacheView(self, pos, mask[:, None], tensor(valid), tensor(slots), tensor(read))
        return tensor(tokens), view

    def commit(self, seq: SequenceCache, new: list[int]) -> None:
        """Record tokens whose K/V were just written, and publish full blocks."""
        seq.tokens += new
        if self.prefix_caching:
            while (len(seq.keys) + 1) * self.block_size <= len(seq):
                i = len(seq.keys)
                key = self._key(seq, i, seq.tokens)
                seq.keys.append(key)
                self.allocator.register(seq.blocks[i], key)

    def truncate(self, seq: SequenceCache, length: int) -> None:
        """Forget tokens past length. Speculative decoding uses this to undo guesses."""
        if self.prefix_caching:
            raise RuntimeError("truncate would overwrite shared blocks; disable prefix_caching")
        keep = -(-length // self.block_size)
        for block in seq.blocks[keep:]:
            self.allocator.release(block)
        del seq.blocks[keep:], seq.tokens[length:]

    def free(self, seq: SequenceCache) -> None:
        for block in reversed(seq.blocks):  # so the end of a prefix is evicted first
            self.allocator.release(block)
        seq.blocks, seq.tokens, seq.keys = [], [], []

    def stats(self) -> dict:
        a = self.allocator
        return {
            "bytes": self.bytes,
            "blocks": a.num_blocks,
            "active": a.active,
            "cached": len(a.cached),
            "free": len(a.free),
            "peak_active": a.peak_active,
            "evictions": a.evictions,
        }
