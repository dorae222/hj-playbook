"""QK-Norm의 score와 weight가 글 「Query와 Key도 정규화하면? (QK-Norm과 학습 안정성)」과 같은지 지킨다."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from block import rms_norm
from qk_norm import HEAD2, K_TOY, Q_LAST, gain_for, head2_attention


def test_without_norm():
    s, w = head2_attention(Q_LAST, K_TOY)
    # 글: 정규화 없이 '사과를'의 score 2.83, weight 0.849, 나머지 0.050
    np.testing.assert_allclose(s, [0, 0, 2.828, 0], atol=5e-4)
    np.testing.assert_allclose(w, [0.0502, 0.0502, 0.8494, 0.0502], atol=5e-5)


@pytest.mark.parametrize(
    ("c", "score", "weight", "other", "grad"),
    [
        (0.5, 0.707, 0.40335, 0.198882, 0.240660),
        (1.0, 2.828, 0.84939, 0.050204, 0.127928),
        (1.5, 6.364, 0.99486, 0.001714, 0.005115),
        (2.0, 11.314, 0.99996, 0.000012, 0.000037),
    ],
)
def test_weights_grow(c, score, weight, other, grad):
    s, w = head2_attention(Q_LAST, K_TOY, scale=c)
    # 글의 표: W_Q, W_K가 c배면 score는 c²배, weight는 한 token에 붙고 기울기 w(1 - w)가 사라진다
    assert round(s[2], 3) == score and round(w[2], 5) == weight and round(w[0], 6) == other
    assert round(w[2] * (1 - w[2]), 6) == grad


def test_qk_norm_fixes_length():
    # 글: 정규화한 Query (1.414, 0, 1.414, 0), Key는 모두 길이 2
    np.testing.assert_allclose(rms_norm(Q_LAST), [1.4142, 0, 1.4142, 0], atol=5e-5)
    np.testing.assert_allclose(np.linalg.norm(rms_norm(K_TOY), axis=1), 2.0, atol=1e-6)
    # 글: QK-Norm 뒤 score 2, weight 0.711, 나머지 0.096. c가 0.5든 100이든 같다
    for c in (0.5, 1, 1.5, 2, 3, 4, 100):
        s, w = head2_attention(Q_LAST, K_TOY, scale=c, norm="all")
        assert round(s[2], 4) == 2.0 and round(w[2], 5) == 0.71123 and round(w[0], 3) == 0.096


@pytest.mark.parametrize(
    ("g", "score", "weight"), [(0.5, 0.5, 0.355), (1.5, 4.5, 0.968), (2, 8, 0.999)]
)
def test_gain(g, score, weight):
    s, w = head2_attention(Q_LAST, K_TOY, norm="all", gain=g)
    # 글의 gain 표: score는 g²배
    assert round(s[2], 4) == score and round(w[2], 3) == weight


def test_gain_that_restores():
    # 글: gain 1.189이면 정규화 전의 0.849가 돌아온다(score 2.83)
    g = gain_for(0.849)
    s, _ = head2_attention(Q_LAST, K_TOY, norm="all", gain=g)
    assert (g, round(s[2], 2)) == (1.189, 2.83)


def test_per_head_norm_like_qwen3():
    # Qwen3처럼 head 2의 두 칸에만 걸면 score 1.414, weight 0.578. 이것도 c와 상관없다
    for c in (1, 100):
        s, w = head2_attention(Q_LAST, K_TOY, scale=c, norm="head")
        assert round(s[2], 3) == 1.414 and round(w[2], 3) == 0.578


def test_matches_torch():
    # 글의 PyTorch 대조: F.rms_norm과 F.scaled_dot_product_attention이 0.711을 낸다
    q = F.rms_norm(torch.tensor(Q_LAST), (4,), eps=1e-6)[HEAD2][None, None, None]
    k = F.rms_norm(torch.tensor(K_TOY), (4,), eps=1e-6)[:, HEAD2][None, None]
    v = torch.eye(4, dtype=torch.float64)[None, None]  # weight를 그대로 꺼내려고 V = 단위행렬
    w = F.scaled_dot_product_attention(q, k, v)[0, 0, 0].numpy()
    np.testing.assert_allclose(w, head2_attention(Q_LAST, K_TOY, norm="all")[1], atol=1e-12)
