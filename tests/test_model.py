import pytest
import torch
from conftest import build
from torch import nn

from tinyserve.attention import causal_mask, manual_attention
from tinyserve.embeddings import RotaryEmbedding, embed_text
from tinyserve.model import Transformer, model_bytes
from tinyserve.quantization import (
    QuantizedLinear,
    dequantize_int4,
    quantize_int4,
    quantize_int8,
    quantize_model,
)
from tinyserve.tokenizer import BPETokenizer

TEXT = "the cat sat on the mat, and the other cat sat on the hat. " * 20


@pytest.mark.parametrize(
    "text", ["", "the cat", "  spaces\n\n\ttabs ", "नमस्ते दुनिया 🚀", "a_b __init__ 42.5%", "\x00é"]
)
def test_tokenizer_round_trip(text, tmp_path):
    tok = BPETokenizer.train(TEXT, 280)
    assert tok.decode(tok.encode(text)) == text
    tok.save(tmp_path / "t.json")
    assert BPETokenizer.load(tmp_path / "t.json").encode(text) == tok.encode(text)


def test_tokenizer_compresses_and_learns_most_frequent_pair_first():
    tok = BPETokenizer.train("ababab ab ab xy", 257)
    assert tok.vocab[256] == b"ab"
    tok = BPETokenizer.train(TEXT, 300)
    assert len(tok.encode(TEXT)) < len(TEXT) / 2


def test_rope_dot_product_depends_only_on_distance():
    rope = RotaryEmbedding(8, 64).double()
    q, k = torch.randn(2, 1, 1, 1, 8, dtype=torch.float64)

    def score(i, j):
        return (rope(q, torch.tensor([[i]])) * rope(k, torch.tensor([[j]]))).sum()

    assert torch.allclose(score(5, 2), score(45, 42), atol=1e-5)
    assert not torch.allclose(score(5, 2), score(5, 4), atol=1e-3)


def test_text_embedding_is_unit_length(model):
    a, b = embed_text(model, [1, 2, 3]), embed_text(model, [50, 60, 70])
    assert torch.isclose(a.norm(), torch.tensor(1.0, dtype=a.dtype))
    assert a @ a > a @ b


def test_manual_attention_matches_pytorch():
    q, k, v = torch.randn(3, 2, 4, 10, 8, dtype=torch.float64)
    mask = causal_mask(10, q.device)
    fused = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert torch.allclose(manual_attention(q, k, v, mask), fused)


def test_attention_is_causal(model):
    a = torch.randint(97, (1, 20))
    b = a.clone()
    b[0, 12:] = 5
    assert torch.allclose(model(a)[0, :12], model(b)[0, :12])


def test_kv_heads_are_shared():
    assert build(0, n_kv_heads=1).blocks[0].attn.kv.out_features == 2 * 8
    assert build(0, n_kv_heads=4).blocks[0].attn.kv.out_features == 2 * 32


def test_checkpoint_round_trip(model, tmp_path):
    model.save(tmp_path / "m.pt")
    x = torch.randint(97, (1, 10))
    loaded = Transformer.load(tmp_path / "m.pt")
    assert torch.allclose(loaded(x).double(), model(x), atol=0.05)


def test_int8_error_is_at_most_half_a_step():
    w = torch.randn(16, 64)
    q, scale = quantize_int8(w)
    assert q.dtype == torch.int8
    assert ((q * scale - w).abs() <= scale / 2 + 1e-6).all()


def test_int4_error_is_at_most_half_a_step_and_is_packed():
    w = torch.randn(16, 64)
    q, scale = quantize_int4(w, 32)
    assert q.numel() == w.numel() // 2 and q.element_size() == 1
    error = (dequantize_int4(q, scale) - w).abs().reshape(16, 2, 32)
    assert (error <= scale / 2 + 1e-6).all()


def test_quantized_models_shrink_and_leave_the_original_alone():
    model = build(0, dim=64).float()
    x = torch.randint(97, (2, 12))
    base = model(x)
    int8, int4 = quantize_model(model, 8), quantize_model(model, 4)
    assert model_bytes(int4) < model_bytes(int8) < model_bytes(model)
    assert (int8(x) - base).abs().mean() < (int4(x) - base).abs().mean() < base.abs().mean()
    assert all(isinstance(m, QuantizedLinear) for m in (int8.blocks[0].up, int8.blocks[0].attn.q))
    assert isinstance(model.blocks[0].up, nn.Linear)
