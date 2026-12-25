"""Measure what each technique does, on the trained models and held-out text."""

from __future__ import annotations

import json
import platform
import random
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .engine import Engine
from .kv_cache import PagedKVCache
from .memory import block_bytes
from .model import model_bytes
from .quantization import quantize_model
from .router import calibrate, difficulty
from .sampling import SamplingParams
from .speculative import SpeculativeDecoder
from .train import evaluate, load, load_tokenizer, split_text

BLOCK = 16


def timed(fn, device, repeats=3):
    """Median wall-clock seconds, and the last result."""
    times = []
    for _ in range(repeats):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        result = fn()
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return statistics.median(times), result


def engine(model, **kw):
    return Engine(model, **{"num_blocks": 512, "block_size": BLOCK, **kw})


class Report:
    def __init__(self):
        self.lines, self.data = [], {}

    def section(self, title, header, rows, note=""):
        self.data[title] = [dict(zip(header, r)) for r in rows]
        block = [f"### {title}", "", "| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
        block += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
        block += ["", note, ""] if note else [""]
        print("\n".join(block), flush=True)
        self.lines += block


@torch.inference_mode()
def bench_attention(rep, model, device):
    x = torch.randint(model.cfg.vocab_size, (8, 256), device=device)
    rows = []
    for fused in (False, True):
        for b in model.blocks:
            b.attn.fused = fused
        t, _ = timed(lambda: model.hidden(x), device, 5)
        rows.append(["fused (PyTorch SDPA)" if fused else "written out", f"{t * 1000:.0f} ms"])
    rep.section("Attention kernel", ["implementation", "8 x 256 tokens"], rows)


@torch.inference_mode()
def bench_kv_cache(rep, model, ids, device):
    prompt, n = ids[:64], 128

    def uncached():
        tokens = list(prompt)
        for _ in range(n):
            last = torch.tensor([len(tokens) - 1], device=device)
            logits = model(torch.tensor([tokens], device=device), last=last)
            tokens.append(int(logits[0].argmax()))
        return tokens[len(prompt) :]

    t0, _ = timed(uncached, device)
    t1, _ = timed(lambda: engine(model).generate([prompt], SamplingParams(n))[0].output, device)
    rep.section(
        "KV cache",
        ["mode", "tokens/s", "speedup"],
        [["recompute", f"{n / t0:.0f}", "1.0x"], ["cached", f"{n / t1:.0f}", f"{t0 / t1:.1f}x"]],
        "One request: 64 prompt tokens, 128 generated.",
    )


def workload(ids, n=32):
    """Short and long requests mixed, as in real traffic."""
    rng = random.Random(0)
    out = []
    for _ in range(n):
        start, length = rng.randrange(len(ids) - 100), rng.randint(8, 80)
        out.append((ids[start : start + length], rng.choice([8, 16, 32, 128])))
    return out


def run(e, work):
    requests = [e.submit(p, SamplingParams(n)) for p, n in work]
    while e.busy:
        e.step()
    return e, requests


def bench_batching(rep, model, ids, device):
    work, rows = workload(ids), []
    total = sum(n for _, n in work)
    modes = [("one at a time", 1, True), ("static, batch 8", 8, False), ("continuous, batch 8", 8, True)]
    for name, size, continuous in modes:
        t, (e, rs) = timed(
            lambda s=size, c=continuous: run(engine(model, max_batch=s, continuous=c), work), device
        )
        ttft = statistics.mean(r.first_token - r.submitted for r in rs)
        rows.append([name, f"{total / t:.0f}", f"{ttft:.2f} s", e.steps])
    rep.section(
        "Continuous batching",
        ["mode", "tokens/s", "mean time to first token", "engine steps"],
        rows,
        f"32 requests submitted together, {total} generated tokens.",
    )


def bench_prefix(rep, model, ids, device):
    rng, rows = random.Random(1), []
    starts = [rng.randrange(len(ids) - 8) for _ in range(16)]
    prompts = [ids[:192] + ids[s : s + 8] for s in starts]
    for on in (False, True):

        def go(on=on):
            e = engine(model, prefix_caching=on)
            return e.generate(prompts[:1], SamplingParams(4)) + e.generate(prompts[1:], SamplingParams(4))

        t, rs = timed(go, device)
        share = sum(r.cached_tokens for r in rs) / sum(len(r.prompt) for r in rs)
        rows.append(["on" if on else "off", f"{share:.0%}", f"{t:.2f} s"])
    rep.section(
        "Prefix caching",
        ["prefix cache", "prompt tokens reused", "total time"],
        rows,
        "16 prompts sharing their first 192 tokens, 4 tokens generated for each.",
    )


def bench_speculative(rep, large, small, ids, device):
    prompts = [ids[i : i + 32] for i in range(0, len(ids) - 32, len(ids) // 6)][:6]
    params, n = SamplingParams(96), 96 * len(prompts)

    def baseline():
        return [engine(large).generate([p], params)[0].output for p in prompts]

    t0, expected = timed(baseline, device)
    rows = [["large model alone", "-", n, f"{n / t0:.0f}", "1.00x"]]
    for k in (2, 4, 8):
        decoder = SpeculativeDecoder(large, small, k)
        t, results = timed(lambda d=decoder: [d.generate(p, params) for p in prompts], device)
        same = sum(out == e for (out, _), e in zip(results, expected))
        accepted = sum(s.accepted for _, s in results) / sum(s.proposed for _, s in results)
        calls = sum(s.target_calls for _, s in results)
        rows.append([f"k={k}", f"{accepted:.0%}", calls, f"{n / t:.0f}", f"{t0 / t:.2f}x"])
        rep.data.setdefault("speculative_identical", {})[k] = f"{same}/{len(prompts)}"
    same = ", ".join(f"k={k}: {v}" for k, v in rep.data["speculative_identical"].items())
    rep.section(
        "Speculative decoding",
        ["mode", "guesses accepted", "large-model calls", "tokens/s", "speedup"],
        rows,
        f"Greedy, one request at a time. Outputs identical to the large model alone: {same}.",
    )


def bench_quantization(rep, model, ids, device):
    data, rows = torch.tensor(ids), []
    for name, m in [
        ("float32", model),
        ("int8", quantize_model(model, 8)),
        ("int4", quantize_model(model, 4)),
    ]:
        t, _ = timed(lambda m=m: engine(m).generate([ids[:32]], SamplingParams(96)), device)
        rows.append([name, f"{model_bytes(m) / 1e6:.2f} MB", f"{evaluate(m, data):.4f}", f"{96 / t:.0f}"])
    rep.section(
        "Quantization",
        ["weights", "size", "held-out loss", "tokens/s"],
        rows,
        "Weights are expanded to float on every call, so this saves memory, not time.",
    )


@torch.inference_mode()
def bench_routing(rep, large, small, ids, device):
    """Route on the first 64 tokens of a passage; score the next 64."""
    starts = range(0, len(ids) - 128, (len(ids) - 128) // 256)
    passages = [ids[s : s + 128] for s in starts][:256]

    def loss(model, p):
        x = torch.tensor([p], device=device)
        return F.cross_entropy(model(x)[0, 63:-1], x[0, 64:]).item()

    scores = [difficulty(small, p[:64]) for p in passages]
    s_loss = [loss(small, p) for p in passages]
    l_loss = [loss(large, p) for p in passages]
    n, half = len(passages), len(passages) // 2
    # Calibrate on every other passage and report on the rest.
    held = range(1, n, 2)
    threshold = calibrate(scores[::2], 0.5)
    to_large = {i for i in held if scores[i] > threshold}
    share = len(to_large) / len(held)
    mean_s = statistics.mean(s_loss[i] for i in held)
    mean_l = statistics.mean(l_loss[i] for i in held)
    routed = statistics.mean(l_loss[i] if i in to_large else s_loss[i] for i in held)
    chance = share * mean_l + (1 - share) * mean_s
    best = sorted(held, key=lambda i: l_loss[i] - s_loss[i])[: len(to_large)]
    ideal = statistics.mean(l_loss[i] if i in set(best) else s_loss[i] for i in held)
    rep.section(
        "Model routing",
        ["policy", "sent to large", "loss on continuation"],
        [
            ["always small", "0%", f"{mean_s:.3f}"],
            ["random", f"{share:.0%}", f"{chance:.3f}"],
            ["router (entropy)", f"{share:.0%}", f"{routed:.3f}"],
            ["perfect hindsight", f"{share:.0%}", f"{ideal:.3f}"],
            ["always large", "100%", f"{mean_l:.3f}"],
        ],
        f"Threshold calibrated on {half} held-out passages, measured on {len(held)} others. "
        "The gap between the two models is small, and prompt entropy barely predicts where it lies.",
    )


def bench_memory(rep, model, ids, device):
    work, cfg = workload(ids), model.cfg
    per_block = block_bytes(cfg, BLOCK, model.dtype)
    e, base = run(engine(model, max_batch=16, prefix_caching=False), work)
    peak = e.cache.allocator.peak_active
    reserved = 16 * cfg.max_seq_len // BLOCK
    small_pool = peak // 2
    tight, rs = run(engine(model, num_blocks=small_pool, max_batch=16), work)
    same = sum(a.output == b.output for a, b in zip(base, rs))
    rep.section(
        "KV memory",
        ["strategy", "KV memory", "preemptions"],
        [
            ["reserve the maximum length for 16 slots", f"{reserved * per_block / 1e6:.1f} MB", "-"],
            ["paged, peak use", f"{peak * per_block / 1e6:.1f} MB", e.preemptions],
            ["paged, pool cut to half that", f"{small_pool * per_block / 1e6:.1f} MB", tight.preemptions],
        ],
        f"Same 32 requests, up to 16 at once. All {len(rs)} finish in the half-size pool, "
        f"{same} with output identical to the full-size run.",
    )


@torch.inference_mode()
def bench_last_logit(rep, model, ids, device):
    """Large vocabularies make this matter more; here it is only 512."""
    prompts = [ids[i * 200 : i * 200 + 200] for i in range(8)]
    last, rows = torch.full((8,), 199, device=device), []
    for name, arg in [("all positions", None), ("last position only", last)]:

        def go(arg=arg):
            cache = PagedKVCache(model.cfg, 128, BLOCK, device, model.dtype)
            seqs = [cache.start([]) for _ in prompts]
            for s in seqs:
                cache.reserve(s, 200)
            return model(*cache.view(seqs, prompts), arg)

        t, out = timed(go, device, 5)
        rows.append([name, f"{t * 1000:.0f} ms", f"{out.numel() * out.element_size() / 1e6:.2f} MB"])
    rep.section("Prefill logits", ["computed for", "8 x 200 tokens", "logits memory"], rows)


def main(device: str, out: str | None) -> None:
    small, large, tok = load("small", device), load("large", device), load_tokenizer()
    ids = tok.encode(split_text()[1])
    engine(large).generate([ids[:32]], SamplingParams(8))  # warm-up
    rep = Report()
    bench_attention(rep, large, device)
    bench_last_logit(rep, large, ids, device)
    bench_kv_cache(rep, large, ids, device)
    bench_batching(rep, large, ids, device)
    bench_prefix(rep, large, ids, device)
    bench_memory(rep, large, ids, device)
    bench_speculative(rep, large, small, ids, device)
    bench_quantization(rep, large, ids, device)
    bench_routing(rep, large, small, ids, device)
    if out:
        folder = Path(out)
        folder.mkdir(parents=True, exist_ok=True)
        name = torch.cuda.get_device_name() if device == "cuda" else platform.machine()
        head = (
            "# Benchmark results\n\n"
            f"Measured by `python -m tinyserve bench` with PyTorch {torch.__version__} on "
            f"{device} ({name}, {torch.get_num_threads()} threads). Times are medians of "
            "repeated runs.\n\n"
        )
        (folder / "RESULTS.md").write_text(head + "\n".join(rep.lines).rstrip() + "\n")
        (folder / "results.json").write_text(json.dumps(rep.data, indent=2) + "\n")
