"""Train the tokenizer and the two models that ship with the project."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .model import ModelConfig, Transformer
from .tokenizer import BPETokenizer

ROOT = Path(__file__).resolve().parent.parent
DATA, CHECKPOINTS = ROOT / "data" / "shakespeare.txt", ROOT / "checkpoints"
VOCAB = 512
CONFIGS = {
    "small": ModelConfig(VOCAB, dim=96, n_layers=2, n_heads=4, n_kv_heads=2),
    "large": ModelConfig(VOCAB, dim=256, n_layers=6, n_heads=8, n_kv_heads=2),
}


def split_text() -> tuple[str, str]:
    """First 90% for training, last 10% held out."""
    text = DATA.read_text()
    cut = int(len(text) * 0.9)
    return text[:cut], text[cut:]


def load(name: str, device: str = "cpu") -> Transformer:
    return Transformer.load(CHECKPOINTS / f"{name}.pt", device)


def load_tokenizer() -> BPETokenizer:
    return BPETokenizer.load(CHECKPOINTS / "tokenizer.json")


@torch.inference_mode()
def evaluate(model: Transformer, data: torch.Tensor, seq_len: int = 128, windows: int = 128):
    """Mean next-token loss (nats) over evenly spaced held-out windows."""
    total = 0.0
    starts = torch.linspace(0, len(data) - seq_len - 1, windows).long()
    for chunk in starts.split(16):
        batch = torch.stack([data[s : s + seq_len + 1] for s in chunk]).to(model.device)
        loss = F.cross_entropy(model(batch[:, :-1]).flatten(0, 1), batch[:, 1:].flatten())
        total += loss.item() * len(chunk)
    return total / windows


def train_model(name, train_ids, val_ids, steps, device, batch=16, seq_len=128, lr=2e-3):
    torch.manual_seed(0)
    model = Transformer(CONFIGS[name]).to(device)
    decay = [p for p in model.parameters() if p.dim() > 1]
    rest = [p for p in model.parameters() if p.dim() <= 1]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": rest, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
    )
    warmup = max(1, steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min((s + 1) / warmup, 0.05 + 0.95 * (1 + math.cos(math.pi * s / steps)) / 2),
    )
    best, began = float("inf"), time.time()
    for step in range(1, steps + 1):
        starts = torch.randint(len(train_ids) - seq_len - 1, (batch,))
        x = torch.stack([train_ids[s : s + seq_len + 1] for s in starts]).to(device)
        loss = F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        schedule.step()
        if step % 250 == 0 or step == steps:
            val = evaluate(model, val_ids)
            print(
                f"{name} step {step}/{steps} train {loss.item():.3f} val {val:.3f} "
                f"({time.time() - began:.0f}s)",
                flush=True,
            )
            if val < best:  # keep the checkpoint that does best on held-out text
                best = val
                model.save(CHECKPOINTS / f"{name}.pt")
    return best


def main(steps: int, device: str, names: list[str]) -> None:
    CHECKPOINTS.mkdir(exist_ok=True)
    train_text, val_text = split_text()
    path = CHECKPOINTS / "tokenizer.json"
    if not path.exists():
        BPETokenizer.train(train_text, VOCAB).save(path)
    tok = load_tokenizer()
    train_ids, val_ids = torch.tensor(tok.encode(train_text)), torch.tensor(tok.encode(val_text))
    print(f"{len(train_ids):,} training tokens, {len(val_ids):,} held out")
    log = CHECKPOINTS / "training.json"
    results = json.loads(log.read_text()) if log.exists() else {}
    for name in names:
        val = train_model(name, train_ids, val_ids, steps, device)
        params = sum(p.numel() for p in Transformer(CONFIGS[name]).parameters())
        results[name] = {"params": params, "steps": steps, "val_loss": round(val, 4)}
    log.write_text(json.dumps(results, indent=2) + "\n")
