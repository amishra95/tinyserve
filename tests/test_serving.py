import random

import pytest
import torch
from conftest import build, naive_greedy

from tinyserve.engine import Engine
from tinyserve.kv_cache import PagedKVCache
from tinyserve.memory import BlockAllocator, OutOfBlocks, block_bytes, plan_blocks
from tinyserve.quantization import quantize_model
from tinyserve.router import Router, calibrate, difficulty
from tinyserve.sampling import SamplingParams, probabilities
from tinyserve.speculative import SpeculativeDecoder, verify

GREEDY = SamplingParams(max_tokens=20)


def check_no_leak(engine):
    a = engine.cache.allocator
    assert a.active == 0 and a.available == a.num_blocks
    assert len(set(a.free) | set(a.cached)) == a.num_blocks


def test_allocator_never_double_books_a_block():
    rng = random.Random(0)
    a, held = BlockAllocator(8), []
    for step in range(3000):
        if held and rng.random() < 0.5:
            a.release(held.pop(rng.randrange(len(held))))
        elif a.available:
            block = a.allocate()
            assert block not in held
            held.append(block)
            if rng.random() < 0.5:
                a.register(block, (None, (step,)))
        else:
            with pytest.raises(OutOfBlocks):
                a.allocate()
        assert a.active == len(held)
        assert len(a.block_of) == len(a.key_of)
    for block in held:
        a.release(block)
    with pytest.raises(ValueError):
        a.release(0)


def test_plan_blocks_respects_the_budget(model):
    size = block_bytes(model.cfg, 16, torch.float32)
    assert size == 2 * 2 * 2 * 8 * 16 * 4  # k+v, layers, kv heads, head dim, tokens, bytes
    cpu = torch.device("cpu")
    assert plan_blocks(model.cfg, 16, torch.float32, cpu, budget_bytes=10 * size + 1) == 10
    with pytest.raises(ValueError):
        plan_blocks(model.cfg, 16, torch.float32, cpu, budget_bytes=size - 1)


@pytest.mark.parametrize("chunk", [1, 7, 30])
@torch.inference_mode()
def test_cached_logits_match_full_recompute(model, chunk):
    tokens = torch.randint(97, (30,)).tolist()
    cache = PagedKVCache(model.cfg, 8, 4, dtype=torch.float64)
    seq, rows = cache.start(tokens), []
    for i in range(0, 30, chunk):
        new = tokens[i : i + chunk]
        cache.reserve(seq, len(new))
        ids, view = cache.view([seq], [new])
        rows.append(model(ids, view)[0])
        cache.commit(seq, new)
    assert torch.allclose(torch.cat(rows), model(torch.tensor([tokens]))[0], atol=1e-6)


@pytest.mark.parametrize("continuous", [True, False])
@pytest.mark.parametrize("step_tokens", [9, 256])
def test_batched_output_matches_one_at_a_time(model, prompts, continuous, step_tokens):
    engine = Engine(model, 64, 8, 4, step_tokens, continuous=continuous)
    for r, p in zip(engine.generate(prompts, GREEDY), prompts):
        assert r.output == naive_greedy(model, p, 20)
    check_no_leak(engine)


@pytest.mark.parametrize("prefix_caching", [True, False])
@pytest.mark.parametrize("step_tokens", [9, 256])
def test_preemption_does_not_change_output(model, prompts, prefix_caching, step_tokens):
    # 9 blocks of 8 tokens cannot hold eight requests of up to 60 tokens.
    engine = Engine(model, 9, 8, 8, step_tokens, prefix_caching)
    requests = engine.generate(prompts, GREEDY)
    assert engine.preemptions > 0
    for r, p in zip(requests, prompts):
        assert r.output == naive_greedy(model, p, 20)
    check_no_leak(engine)


def test_a_late_request_joins_a_running_batch(model):
    engine = Engine(model, 64, 8)
    first = engine.submit([1, 2, 3], SamplingParams(max_tokens=30))
    for _ in range(5):
        engine.step()
    late = engine.submit([4, 5], SamplingParams(max_tokens=2))
    while not late.done:
        engine.step()
    assert not first.done


def test_prefix_cache_is_reused_and_harmless(model):
    shared = list(range(40))
    engine = Engine(model, 64, 8)
    engine.generate([shared + [50]], GREEDY)
    (r,) = engine.generate([shared + [60, 61]], GREEDY)
    assert r.cached_tokens == 40
    assert r.output == naive_greedy(model, shared + [60, 61], 20)
    (r,) = engine.generate([[90] + shared], GREEDY)  # same tokens, shifted: no match
    assert r.cached_tokens == 0


def test_sampling_is_reproducible_per_request(model, prompts):
    params = SamplingParams(max_tokens=10, temperature=1.0, seed=7)
    alone = Engine(model, 64, 8).generate(prompts[:1], params)[0].output
    assert Engine(model, 64, 8).generate(prompts, params)[0].output == alone


def test_engine_rejects_impossible_requests(model):
    engine = Engine(model, 4, 8)
    for prompt, n in (([], 5), ([1] * 30, 5)):
        with pytest.raises(ValueError):
            engine.submit(prompt, SamplingParams(max_tokens=n))


def test_cancel_frees_blocks(model):
    engine = Engine(model, 64, 8)
    r = engine.submit([1, 2, 3], GREEDY)
    engine.step()
    engine.cancel(r)
    assert not engine.busy
    check_no_leak(engine)


def test_top_k_and_top_p():
    logits = torch.tensor([0.5, 0.3, 0.15, 0.05]).log()
    p = probabilities(logits, SamplingParams(temperature=1, top_k=2))
    assert torch.allclose(p, torch.tensor([0.625, 0.375, 0, 0]))
    p = probabilities(logits, SamplingParams(temperature=1, top_p=0.75))
    assert torch.allclose(p, torch.tensor([0.625, 0.375, 0, 0]))


@pytest.mark.parametrize("k", [1, 4, 9])
def test_speculative_greedy_matches_target(model, draft, prompts, k):
    for p in prompts:
        out, stats = SpeculativeDecoder(model, draft, k).generate(p, GREEDY)
        assert out == naive_greedy(model, p, 20)
        assert stats.target_calls + stats.accepted == 20


def test_perfect_draft_is_always_accepted(model):
    _, stats = SpeculativeDecoder(model, model, 4).generate([1, 2, 3], GREEDY)
    assert stats.acceptance_rate == 1 and stats.target_calls == 4


def test_verify_samples_exactly_from_the_target():
    g = torch.Generator().manual_seed(0)
    target = torch.tensor([[0.6, 0.3, 0.1], [0.1, 0.1, 0.8]])
    draft = torch.tensor([[0.1, 0.2, 0.7]])  # a deliberately bad draft
    n, counts = 20_000, torch.zeros(3)
    for _ in range(n):
        guess = int(torch.multinomial(draft[0], 1, generator=g))
        accepted, following = verify(target, draft, [guess], g)
        counts[guess if accepted else following] += 1
    assert torch.allclose(counts / n, target[0], atol=0.015)


def test_quantized_model_runs_in_the_engine(prompts):
    model = quantize_model(build(0).float(), 8).double()
    engine = Engine(model, 64, 8)
    for r, p in zip(engine.generate(prompts, GREEDY), prompts):
        assert r.output == naive_greedy(model, p, 20)


def test_router(model, draft, prompts):
    scores = [difficulty(draft, p) for p in prompts]
    threshold = calibrate(scores, 0.5)
    router = Router(Engine(draft, 64, 8), Engine(model, 64, 8), threshold)
    picks = [router.route(p).model for p in prompts]
    assert picks.count("large") == 4
    assert picks == ["large" if s > threshold else "small" for s in scores]
    assert calibrate(scores, 0) > max(scores) and calibrate(scores, 1) < min(scores)

    # Forced choice, then spill-over once that engine has a queue.
    for _ in range(2):
        route, _ = router.submit(prompts[0], GREEDY, "large")
        assert route.model == "large"
    hard = prompts[scores.index(max(scores))]
    assert router.route(hard).model == "small"
    while router.busy:
        router.step()
    with pytest.raises(ValueError):
        router.submit(prompts[0], GREEDY, "huge")
    with pytest.raises(ValueError):
        router.submit([], GREEDY)
