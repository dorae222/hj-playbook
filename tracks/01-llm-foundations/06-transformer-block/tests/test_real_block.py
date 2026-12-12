"""numpy로 다시 짠 Qwen3 decoder layer가 Hugging Face 출력과 같은지, parameter 수가 맞는지 지킨다."""

import numpy as np
import pytest
import torch
from block import rms_norm, swiglu
from real_block import (
    QWEN3_BLOCK,
    block_params,
    capture_layer_io,
    decoder_layer,
    load_layer,
    model_params,
)

SENTENCE = "The cat sat down"  # lesson 03~05와 같은 문장


@pytest.fixture(scope="module")
def qwen3_io(qwen3_dir, qwen3_model):
    import real_model

    ids = real_model.load_hf_tokenizer(qwen3_dir)(SENTENCE, return_tensors="pt").input_ids
    with capture_layer_io(qwen3_model) as rec, torch.no_grad():
        qwen3_model(ids)
    return rec


def test_config_and_shapes(qwen3_dir):
    import real_model

    cfg = real_model.load_config(qwen3_dir)
    s = QWEN3_BLOCK
    # BlockShape 기본값이 config.json과 같다(intermediate 3072 = hidden의 3배, 8/3배가 아니다)
    assert (cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"]) == (
        s.hidden,
        s.heads,
        s.kv_heads,
    )
    assert (cfg["head_dim"], cfg["intermediate_size"], cfg["rms_norm_eps"]) == (128, 3072, 1e-6)
    w = load_layer(qwen3_dir, 0)
    # q_norm, k_norm은 head 하나의 128칸(OLMo 2는 4096칸 전체), FFN은 [3072, 1024]와 [1024, 3072]
    assert (w.q_norm.shape, w.k_norm.shape, w.input_norm.shape) == ((128,), (128,), (1024,))
    assert (w.gate.shape, w.up.shape, w.down.shape) == ((3072, 1024), (3072, 1024), (1024, 3072))


def test_param_count(qwen3_model):
    # layer 하나 15,730,944개(attention 6,291,456, FFN 9,437,184, norm 2,304), 모델 596,049,920개
    assert block_params() == {
        "attention": 6_291_456,
        "mlp": 9_437_184,
        "norms": 2_304,
        "total": 15_730_944,
    }
    assert model_params() == sum(p.numel() for p in qwen3_model.parameters()) == 596_049_920


@pytest.mark.parametrize("layer", [0, 13, 27])
def test_decoder_layer_matches(qwen3_dir, qwen3_io, layer):
    rec = qwen3_io[layer]
    ours = decoder_layer(rec["x"], load_layer(qwen3_dir, layer))
    # residual 값이 수천까지 커지므로(layer 13에서 약 6,500) 가장 큰 값에 대한 비로 잰다
    for key in ("h", "out"):
        assert np.abs(ours[key] - rec[key]).max() / np.abs(rec[key]).max() < 1e-5


def test_modules_match(qwen3_dir, qwen3_model):
    layer = qwen3_model.model.layers[0]
    w = load_layer(qwen3_dir, 0)
    x = torch.randn(3, 1024, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        hf_norm, hf_mlp = layer.post_attention_layernorm(x), layer.mlp(x)
    # Qwen3RMSNorm과 Qwen3MLP가 numpy rms_norm, swiglu와 같다(float32 정밀도)
    np.testing.assert_allclose(
        hf_norm.numpy(), rms_norm(x.double().numpy(), w.post_norm), atol=1e-4
    )
    ours = swiglu(x.double().numpy(), w.gate, w.up, w.down)["out"]
    np.testing.assert_allclose(hf_mlp.numpy(), ours, atol=1e-4)
