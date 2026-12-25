"""A Llama-style decoder: RMSNorm, RoPE, grouped-query attention, SwiGLU."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .attention import GroupedQueryAttention, causal_mask
from .embeddings import RotaryEmbedding, TokenEmbedding


@dataclass
class ModelConfig:
    vocab_size: int = 512
    dim: int = 256
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 2
    max_seq_len: int = 256

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @property
    def ffn_dim(self) -> int:
        return (int(self.dim * 8 / 3) + 31) // 32 * 32


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm, self.ffn_norm = nn.RMSNorm(cfg.dim), nn.RMSNorm(cfg.dim)
        self.attn = GroupedQueryAttention(cfg.dim, cfg.n_heads, cfg.n_kv_heads)
        self.up = nn.Linear(cfg.dim, 2 * cfg.ffn_dim, bias=False)
        self.down = nn.Linear(cfg.ffn_dim, cfg.dim, bias=False)

    def forward(self, x, positions, rope, mask, layer_cache=None):
        x = x + self.attn(self.attn_norm(x), positions, rope, mask, layer_cache)
        gate, value = self.up(self.ffn_norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * value)


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = TokenEmbedding(cfg.vocab_size, cfg.dim)
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = nn.RMSNorm(cfg.dim)

    @property
    def device(self) -> torch.device:
        return self.embed.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.embed.weight.dtype

    def hidden(self, tokens: Tensor, view=None) -> Tensor:
        """view is a kv_cache.CacheView; without one the whole sequence is recomputed."""
        if view is None:
            T = tokens.size(1)
            positions = torch.arange(T, device=tokens.device).expand_as(tokens)
            mask = causal_mask(T, tokens.device)
        else:
            positions, mask = view.positions, view.mask
        x = self.embed(tokens)
        for i, block in enumerate(self.blocks):
            x = block(x, positions, self.rope, mask, view.layer(i) if view else None)
        return self.norm(x)

    def forward(self, tokens: Tensor, view=None, last: Tensor | None = None) -> Tensor:
        """If last is given, return logits only at that index of each row.

        A prompt of T tokens needs one prediction, not T, so this avoids T-1 vocabulary
        projections per sequence during prefill.
        """
        x = self.hidden(tokens, view)
        if last is not None:
            x = x[torch.arange(x.size(0), device=x.device), last]
        return self.embed.unembed(x)

    def save(self, path: str | Path) -> None:
        # Half precision halves the file; weights are converted back on load.
        state = {k: v.half() for k, v in self.state_dict().items()}
        torch.save({"config": asdict(self.cfg), "state": state}, path)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> Transformer:
        ckpt = torch.load(path, map_location=device, weights_only=True)
        model = cls(ModelConfig(**ckpt["config"])).to(device)
        model.load_state_dict({k: v.float() for k, v in ckpt["state"].items()})
        return model.eval()


def model_bytes(model: nn.Module) -> int:
    """Bytes held by weights, including quantized buffers but not the RoPE tables."""
    tensors = list(model.parameters())
    tensors += [b for name, b in model.named_buffers() if not name.startswith("rope.")]
    return sum(t.numel() * t.element_size() for t in tensors)
