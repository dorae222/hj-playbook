"""Qwen3-0.6B의 RoPE가 손으로 짠 numpy 식(rotate_half 배치, base 1,000,000)과 같은지 지킨다."""

import numpy as np
import pytest
import torch
from real_rope import QWEN3_HEAD_DIM, QWEN3_ROPE_THETA, capture_pre_rope, hf_cos_sin
from rope import inv_freq, rope_half, rope_interleaved

SENTENCE = "The cat sat down"  # lesson 03과 같은 문장
THETA = inv_freq(QWEN3_HEAD_DIM, QWEN3_ROPE_THETA)  # [64]


@pytest.fixture(scope="module")
def qwen3_qk(qwen3_dir, qwen3_model):
    import real_model

    ids = real_model.load_hf_tokenizer(qwen3_dir)(SENTENCE, return_tensors="pt").input_ids
    with real_model.capture_attention() as post, capture_pre_rope(qwen3_model) as pre:
        with torch.no_grad():
            qwen3_model(ids)
    return pre, post, ids.shape[1]


def test_inv_freq_and_cos_sin(qwen3_model):
    # 모델의 inv_freq 64개가 base^(-2i/128)과 float32 오차 안에서 같다
    np.testing.assert_allclose(qwen3_model.model.rotary_emb.inv_freq.numpy(), THETA, atol=1e-7)
    cos, sin = hf_cos_sin(qwen3_model, 8)
    angle = np.multiply.outer(np.arange(8), THETA)
    # cos, sin은 앞 절반과 뒤 절반이 같은 각도(cat(freqs, freqs))
    np.testing.assert_allclose(cos, np.cos(np.concatenate([angle, angle], -1)), atol=1e-6)
    np.testing.assert_allclose(sin, np.sin(np.concatenate([angle, angle], -1)), atol=1e-6)


def test_rope_half_matches_every_layer(qwen3_qk):
    pre, post, t = qwen3_qk
    pos = np.arange(t)
    worst = max(
        max(np.abs(rope_half(pre[i][n], pos, THETA) - post[i][m]).max() for n, m in (("q", "query"), ("k", "key")))
        for i in range(28)
    )  # fmt: skip
    # 28 layer의 q, k 모두 numpy로 돌린 값이 Hugging Face와 같다(값의 크기가 수십이라 1e-4)
    assert worst < 1e-4


def test_interleaved_layout_is_wrong_for_hf(qwen3_qk):
    pre, post, t = qwen3_qk
    diff = np.abs(rope_interleaved(pre[0]["q"], np.arange(t), THETA) - post[0]["query"]).max()
    # 논문의 이웃 쌍 배치를 Hugging Face weight에 쓰면 값이 크게 어긋난다(배치가 다르다)
    assert diff > 1.0


def test_real_score_depends_on_distance_only(qwen3_qk):
    pre, _, _ = qwen3_qk
    q, k = pre[0]["q"][0, 3].astype(np.float64), pre[0]["k"][0, 1].astype(np.float64)

    def s(m: int, n: int) -> float:
        return float(rope_half(q, m, THETA) @ rope_half(k, n, THETA))

    # 실제 head 0의 q, k도 위치를 함께 1000 옮기면 점수가 같다(상대 위치만 남는다)
    assert s(1003, 1001) == pytest.approx(s(3, 1), rel=1e-9)
    # 같은 위치에 두면 회전이 상쇄되어 돌리기 전의 내적과 같다
    assert s(3, 3) == pytest.approx(float(q @ k), rel=1e-9)
