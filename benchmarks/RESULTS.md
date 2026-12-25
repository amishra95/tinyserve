# Benchmark results

Measured by `python -m tinyserve bench` with PyTorch 2.16.0+cu132 on cpu (x86_64, 2 threads). Times are medians of repeated runs.

### Attention kernel

| implementation | 8 x 256 tokens |
|---|---|
| written out | 343 ms |
| fused (PyTorch SDPA) | 258 ms |

### Prefill logits

| computed for | 8 x 200 tokens | logits memory |
|---|---|---|
| all positions | 225 ms | 3.28 MB |
| last position only | 219 ms | 0.02 MB |

### KV cache

| mode | tokens/s | speedup |
|---|---|---|
| recompute | 42 | 1.0x |
| cached | 141 | 3.4x |

One request: 64 prompt tokens, 128 generated.

### Continuous batching

| mode | tokens/s | mean time to first token | engine steps |
|---|---|---|---|
| one at a time | 139 | 6.28 s | 1697 |
| static, batch 8 | 294 | 2.35 s | 668 |
| continuous, batch 8 | 465 | 1.01 s | 286 |

32 requests submitted together, 1728 generated tokens.

### Prefix caching

| prefix cache | prompt tokens reused | total time |
|---|---|---|
| off | 0% | 0.84 s |
| on | 90% | 0.17 s |

16 prompts sharing their first 192 tokens, 4 tokens generated for each.

### KV memory

| strategy | KV memory | preemptions |
|---|---|---|
| reserve the maximum length for 16 slots | 12.6 MB | - |
| paged, peak use | 5.1 MB | 0 |
| paged, pool cut to half that | 2.6 MB | 15 |

Same 32 requests, up to 16 at once. All 32 finish in the half-size pool, 32 with output identical to the full-size run.

### Speculative decoding

| mode | guesses accepted | large-model calls | tokens/s | speedup |
|---|---|---|---|---|
| large model alone | - | 576 | 143 | 1.00x |
| k=2 | 56% | 274 | 176 | 1.23x |
| k=4 | 40% | 224 | 153 | 1.07x |
| k=8 | 25% | 198 | 115 | 0.80x |

Greedy, one request at a time. Outputs identical to the large model alone: k=2: 6/6, k=4: 6/6, k=8: 6/6.

### Quantization

| weights | size | held-out loss | tokens/s |
|---|---|---|---|
| float32 | 17.45 MB | 2.8515 | 144 |
| int8 | 4.82 MB | 2.8515 | 95 |
| int4 | 3.18 MB | 2.8542 | 52 |

Weights are expanded to float on every call, so this saves memory, not time.

### Model routing

| policy | sent to large | loss on continuation |
|---|---|---|
| always small | 0% | 2.949 |
| random | 50% | 2.910 |
| router (entropy) | 50% | 2.908 |
| perfect hindsight | 50% | 2.854 |
| always large | 100% | 2.871 |

Threshold calibrated on 128 held-out passages, measured on 128 others. The gap between the two models is small, and prompt entropy barely predicts where it lies.
