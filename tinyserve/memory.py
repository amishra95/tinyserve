"""GPU memory management: a paged allocator for KV-cache blocks, and a budget planner.

One large tensor is reserved up front and handed out in fixed-size blocks. A sequence
takes blocks as it grows, so no space is reserved for tokens it never generates, and
any free block fits any sequence. The same code runs on CPU and CUDA.
"""

from __future__ import annotations

from collections import OrderedDict

import torch


class OutOfBlocks(RuntimeError):
    """The pool is exhausted; the engine reacts by preempting a request."""


class BlockAllocator:
    """Reference-counted blocks, with an LRU of unreferenced blocks kept for reuse.

    Every block is in exactly one state:
      free      contents are meaningless
      active    refcount > 0
      cached    refcount == 0, but its contents may serve a future prompt; evictable
    """

    def __init__(self, num_blocks: int):
        self.num_blocks = num_blocks
        self.free = list(range(num_blocks - 1, -1, -1))
        self.refs = [0] * num_blocks
        self.key_of: dict[int, tuple] = {}
        self.block_of: dict[tuple, int] = {}
        self.cached: OrderedDict[int, None] = OrderedDict()
        self.peak_active = 0
        self.evictions = 0

    @property
    def available(self) -> int:
        return len(self.free) + len(self.cached)

    @property
    def active(self) -> int:
        return self.num_blocks - self.available

    def allocate(self) -> int:
        if self.free:
            block = self.free.pop()
        elif self.cached:
            block, _ = self.cached.popitem(last=False)  # least recently used
            del self.block_of[self.key_of.pop(block)]
            self.evictions += 1
        else:
            raise OutOfBlocks(f"all {self.num_blocks} blocks are in use")
        self.refs[block] = 1
        self.peak_active = max(self.peak_active, self.active)
        return block

    def release(self, block: int) -> None:
        if self.refs[block] <= 0:
            raise ValueError(f"block {block} released twice")
        self.refs[block] -= 1
        if self.refs[block] == 0:
            if block in self.key_of:
                self.cached[block] = None
            else:
                self.free.append(block)

    def register(self, block: int, key: tuple) -> None:
        """Make a full block findable by its content. The first copy wins."""
        if key not in self.block_of and block not in self.key_of:
            self.block_of[key] = block
            self.key_of[block] = key

    def lookup(self, key: tuple) -> int | None:
        """Take a reference to the block with this content, if there is one."""
        block = self.block_of.get(key)
        if block is not None:
            self.cached.pop(block, None)
            self.refs[block] += 1
            self.peak_active = max(self.peak_active, self.active)
        return block


def block_bytes(cfg, block_size: int, dtype: torch.dtype) -> int:
    values = 2 * cfg.n_layers * cfg.n_kv_heads * cfg.head_dim * block_size
    return values * torch.empty(0, dtype=dtype).element_size()


def plan_blocks(
    cfg,
    block_size: int,
    dtype: torch.dtype,
    device: torch.device,
    budget_bytes: int | None = None,
    utilization: float = 0.85,
) -> int:
    """How many blocks fit.

    Call this after the weights are loaded. On CUDA, a share of the memory that is
    actually free is used; the rest is headroom for activations. On CPU, or for a hard
    cap, pass budget_bytes.
    """
    if budget_bytes is None:
        if device.type != "cuda":
            raise ValueError("budget_bytes is required when not running on CUDA")
        budget_bytes = int(torch.cuda.mem_get_info(device)[0] * utilization)
    blocks = budget_bytes // block_bytes(cfg, block_size, dtype)
    if blocks < 1:
        raise ValueError("the budget is smaller than one KV block")
    return blocks
