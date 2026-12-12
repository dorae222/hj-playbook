"""실제 모델의 GQA, o_proj, KV cache byte가 손계산과 같은지 지킨다."""

import numpy as np
import pytest
import torch
from kv_cache import QWEN3_06B, KVShape
from mha import gqa
from real_gqa import cache_report, capture_attn_block

SENTENCE = "The cat sat down"  # lesson 03, 04와 같은 문장


@pytest.fixture(scope="module")
def qwen3_run(qwen3_dir, qwen3_model):
    import real_model

    ids = real_model.load_hf_tokenizer(qwen3_dir)(SENTENCE, return_tensors="pt").input_ids
    with (
        real_model.capture_attention() as rec,
        capture_attn_block(qwen3_model) as blk,
        torch.no_grad(),
    ):
        qwen3_model(ids)
    return rec, blk


@pytest.mark.parametrize("layer", [0, 13, 27])
def test_qwen3_gqa_and_o_proj(qwen3_model, qwen3_run, layer):
    rec, blk = qwen3_run
    r = rec[layer]
    out, w = gqa(r["query"], r["key"], r["value"])
    # Query head 16개가 KV head 8개를 둘씩 읽는 numpy GQA가 Hugging Face와 같다
    np.testing.assert_allclose(w, r["weights"], atol=1e-5)
    np.testing.assert_allclose(out, r["output"], atol=1e-5)
    o_proj = (
        qwen3_model.model.layers[layer].self_attn.o_proj.weight.detach().numpy()
    )  # [1024, 2048]
    # head 16개를 이어 붙인 [T, 2048]에 W_O를 곱하면 attention 블록의 출력 [T, 1024]
    np.testing.assert_allclose(out.reshape(out.shape[0], -1) @ o_proj.T, blk[layer], atol=1e-4)


def test_qwen3_projection_shapes(qwen3_model):
    attn = qwen3_model.model.layers[0].self_attn
    shapes = [
        tuple(getattr(attn, p).weight.shape) for p in ("q_proj", "k_proj", "v_proj", "o_proj")
    ]
    # 글: q_proj [2048, 1024], k_proj·v_proj [1024, 1024](KV head 8개 × 128), o_proj [1024, 2048]
    assert shapes == [(2048, 1024), (1024, 1024), (1024, 1024), (1024, 2048)]


def test_qwen3_cache_bytes(qwen3_dir, qwen3_model):
    import real_model

    tok = real_model.load_hf_tokenizer(qwen3_dir)
    b4, shape = cache_report(qwen3_model, tok(SENTENCE, return_tensors="pt").input_ids)
    b5, _ = cache_report(qwen3_model, tok(SENTENCE + ".", return_tensors="pt").input_ids)
    f32 = KVShape(QWEN3_06B.layers, QWEN3_06B.kv_heads, QWEN3_06B.head_dim, bytes_per_value=4)
    # cache는 KV head 8개 모양 [1, 8, T, 128]이고, token 하나가 float32로 229,376 byte를 더한다(식과 같다)
    assert shape == (1, 8, 4, 128)
    assert b5 - b4 == f32.bytes_per_token() == 229_376
    assert b4 == f32.cache_bytes(4)


def test_gpt2_cache_bytes(gpt2_dir):
    from transformers import GPT2LMHeadModel

    model = GPT2LMHeadModel.from_pretrained(gpt2_dir).eval()
    ids = torch.tensor([[464, 3797, 3332, 866, 13]])  # 글: "The cat sat down" + "."
    b4, shape = cache_report(model, ids[:, :4])
    b5, _ = cache_report(model, ids)
    # 글: GPT-2 float32 cache token 4개 294,912 byte, 5개 368,640 byte, layer 0 Key 모양 [1, 12, T, 64]
    assert (b4, b5, shape) == (294_912, 368_640, (1, 12, 4, 64))
    b4_bf16, _ = cache_report(model.to(torch.bfloat16), ids[:, :4])
    # 글: bfloat16으로 올리면 절반인 147,456 byte
    assert b4_bf16 == 147_456
