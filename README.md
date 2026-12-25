# TinyServe

A small LLM inference engine built from scratch in PyTorch. It covers the ten ideas behind
modern LLM serving in code short enough to read, with trained models included, tests that
check each optimization against plain recomputation, and measured results.

```mermaid
flowchart LR
    A[HTTP or CLI] --> T[Tokenizer] --> R{Router}
    R -->|easy prompts| S[Small-model engine]
    R -->|hard prompts| L[Large-model engine]
    S & L --> B[Continuous batching] --> M[Transformer]
    M <--> K[Paged KV cache] <--> P[Block allocator]
```

## Where each topic lives

| Topic | File | What is implemented |
|---|---|---|
| Tokenization | [`tokenizer.py`](tinyserve/tokenizer.py) | Byte-level BPE: training, encoding, decoding |
| Embeddings | [`embeddings.py`](tinyserve/embeddings.py) | Token vectors, rotary positions (RoPE), pooled text vectors |
| Attention mechanisms | [`attention.py`](tinyserve/attention.py) | Grouped-query attention, written out and with PyTorch's fused kernel |
| KV caching | [`kv_cache.py`](tinyserve/kv_cache.py) | Paged cache, prefix reuse, rollback |
| Continuous batching | [`engine.py`](tinyserve/engine.py) | Per-step scheduling, chunked prompts, preemption |
| Speculative decoding | [`speculative.py`](tinyserve/speculative.py) | Draft model with exact acceptance sampling |
| Quantization | [`quantization.py`](tinyserve/quantization.py) | int8 per channel, packed int4 per group |
| Model routing | [`router.py`](tinyserve/router.py) | Entropy score, calibrated threshold, spill-over when busy |
| Inference optimization | [`bench.py`](tinyserve/bench.py) | Each technique measured on and off |
| GPU memory management | [`memory.py`](tinyserve/memory.py) | Block allocator, reference counts, LRU eviction, budget planning |

## Quick start

```bash
git clone https://github.com/amishra95/tinyserve && cd tinyserve
pip install -e ".[dev]"

python -m tinyserve generate "ROMEO:" --seed 1                  # router picks the model
python -m tinyserve generate "ROMEO:" --speculative 4           # small model drafts for the large one
python -m tinyserve generate "ROMEO:" --model large --quantize 4
python -m tinyserve inspect "My lord, the king is dead." "Go, fetch the wine."
pytest
```

A CUDA GPU is used if there is one; pass `--device cpu` to override.

### HTTP API

```bash
python -m tinyserve serve
curl -N localhost:8000/v1/completions -H 'content-type: application/json' \
  -d '{"prompt": "KING HENRY:", "max_tokens": 60, "stream": true}'
curl localhost:8000/stats    # queue lengths, KV blocks in use, evictions, preemptions
```

`model` can be `auto`, `small` or `large`. The response says which model ran and why.

## Results

Two CPU threads, large model (4.4M parameters). Full tables: [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).
Run `python -m tinyserve bench` for your own machine.

| Technique | Without | With |
|---|---|---|
| KV cache | 42 tokens/s | 141 tokens/s |
| Continuous batching (vs static, batch of 8) | 294 tokens/s | 465 tokens/s |
| Prefix caching, 16 prompts sharing 192 tokens | 0.84 s | 0.17 s |
| Paged KV memory (vs reserving the maximum length) | 12.6 MB | 5.1 MB |
| Speculative decoding, k=2 | 143 tokens/s | 176 tokens/s |
| int4 weights | 17.5 MB, loss 2.852 | 3.2 MB, loss 2.854 |

What did not help here, and why:

- **Quantization is slower** (144 to 52 tokens/s for int4). Weights are expanded to float on
  each call. Real speedups need integer kernels.
- **Long speculation loses.** At k=8 only 25% of guesses are accepted, so drafting costs more
  than it saves.
- **Routing barely beats random** (loss 2.908 vs 2.910 at a 50% split). The mechanism works,
  but these two models are close in quality (2.949 vs 2.871), and prompt entropy says little
  about which passages need the larger one.

## How correctness is checked

An optimized engine should produce the same tokens as a naive one. The tests compare against
a loop that recomputes everything, under batching, chunked prompts, prefix reuse, quantized
weights and a memory pool small enough to force preemption. Speculative decoding must match
the large model exactly when greedy, and match its distribution when sampling, even with a
bad draft model.

## Design notes

- **Paging.** KV memory is one tensor cut into 16-token blocks. A sequence takes blocks as it
  grows, so there is no per-request reservation and no fragmentation between requests.
- **Prefix reuse.** Full blocks are looked up by their content plus everything before them.
  Blocks of finished requests stay available until the space is needed.
- **Preemption.** When blocks run out, the newest request is requeued and its cache is
  recomputed later. The oldest request always makes progress.
- **Scheduling.** Each step decodes running requests first, then spends the remaining token
  budget on prompts, so a long prompt cannot stall streams for more than one chunk.

## Limits

- The models are tiny and trained on Shakespeare. They produce Shakespeare-flavoured text,
  not answers.
- The CUDA code path has not been run on a GPU yet. All results above are from a CPU.
- Blocks are gathered into a contiguous tensor for each layer. Production engines such as
  vLLM use custom kernels that read the pages in place.
- One device only: no tensor parallelism or multi-GPU support.

## Retraining

```bash
python -m tinyserve train --models small --steps 2000   # about 4 minutes on 2 CPU cores
python -m tinyserve train --models large --steps 1250   # about 16 minutes
```

The text is the public-domain [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)
corpus. The last 10% is held out for every loss figure above.
