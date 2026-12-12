"""sinusoidal 위치 벡터와 RoPE의 손계산이 두 글의 숫자와 같은지 지킨다."""

import numpy as np
import pytest
from rope import (
    K_TOY,
    M_TOY,
    N_TOY,
    Q_TOY,
    SENT_A,
    SENT_B,
    half_order,
    inv_freq,
    rope_half,
    rope_interleaved,
    rope_matrix,
    score,
    self_attention,
    sinusoidal,
    words,
)

THETA = inv_freq(4)  # 글의 d = 4, base 10000 -> [1, 0.01]
BITES = 2  # 두 문장 모두 'bites'는 2번 자리


def test_order_is_invisible_without_position():
    out_a, w_a = self_attention(words(SENT_A))
    out_b, w_b = self_attention(words(SENT_B))
    # 글 a: 위치 벡터가 없으면 bites의 weight는 (the, dog, bites, man) 0.235, 0.143, 0.387, 0.235
    np.testing.assert_allclose(w_a[BITES], [0.235, 0.143, 0.387, 0.235], atol=5e-4)
    # 글 a: 단어 순서를 바꿔도 bites의 출력은 (0.378, 0.622, 0.622, 0.143)으로 같다
    np.testing.assert_allclose(out_a[BITES], out_b[BITES], atol=1e-12)
    np.testing.assert_allclose(out_a[BITES], [0.378, 0.622, 0.622, 0.143], atol=5e-4)


def test_sinusoidal_breaks_the_tie():
    pe = sinusoidal(np.arange(4), 4)
    _, w_a = self_attention(words(SENT_A) + pe)
    _, w_b = self_attention(words(SENT_B) + pe)
    # 글 a: PE(1) = (0.841, 0.54, 0.01, 1)
    np.testing.assert_allclose(pe[1], [0.841, 0.540, 0.010, 1.0], atol=5e-4)
    # 글 a: 위치를 더하면 두 문장의 bites weight가 갈린다(0.195, 0.392, … 와 0.203, 0.331, …)
    np.testing.assert_allclose(w_a[BITES], [0.195, 0.392, 0.264, 0.150], atol=5e-4)
    np.testing.assert_allclose(w_b[BITES], [0.203, 0.331, 0.274, 0.192], atol=5e-4)


@pytest.mark.parametrize(
    "k, expected", [(0, 2.0), (1, 1.5403), (2, 0.5837), (3, 0.0096), (4, 0.3456)]
)
def test_sinusoidal_dot_depends_on_distance_only(k, expected):
    dots = [float(sinusoidal(m, 4)[0] @ sinusoidal(m + k, 4)[0]) for m in (0, 2, 50, 1000)]
    # 글 a: PE(m)·PE(m+k)는 m과 상관없이 cos(k) + cos(k/100)
    np.testing.assert_allclose(dots, expected, atol=5e-5)


def test_roformer_toy_numbers():
    rq, rk = rope_interleaved(Q_TOY, M_TOY, THETA), rope_interleaved(K_TOY, N_TOY, THETA)
    # 글 b: R_m q = (-0.99, 0.1411, 1.9691, 1.0595), R_n k = (-0.3012, 1.3818, -0.02, 1.9999)
    np.testing.assert_allclose(rq, [-0.99, 0.1411, 1.9691, 1.0595], atol=5e-5)
    np.testing.assert_allclose(rk, [-0.3012, 1.3818, -0.02, 1.9999], atol=5e-5)
    # 글 b: 쌍별 내적 0.4932, 2.0796을 더한 점수 2.5727. 돌리기 전 q·k는 3.0
    pairs = (rq * rk).reshape(2, 2).sum(axis=1)
    np.testing.assert_allclose(pairs, [0.4932, 2.0796], atol=5e-5)
    assert score(Q_TOY, K_TOY, M_TOY, N_TOY, THETA) == pytest.approx(2.5727, abs=5e-5)
    assert float(Q_TOY @ K_TOY) == 3.0


def test_matrix_and_elementwise_agree():
    # 글 b: 식 (15)의 행렬 곱과 식 (34)의 원소 곱은 차이가 0
    diff = rope_matrix(M_TOY, THETA) @ Q_TOY - rope_interleaved(Q_TOY, M_TOY, THETA)
    assert np.abs(diff).max() < 1e-15


@pytest.mark.parametrize(
    "shift, n_only",
    [(1, 3.4217), (2, 3.0), (5, 0.7480), (10, 0.5391), (100, -2.4539), (1000, 1.7823)],
)
def test_score_depends_on_distance_only(shift, n_only):
    m, n = M_TOY + shift, N_TOY + shift
    # 글 b: q와 k를 함께 옮기면 점수는 언제나 2.5727
    assert score(Q_TOY, K_TOY, m, n, THETA) == pytest.approx(2.5727, abs=5e-5)
    # 글 b: k만 옮기면 거리가 바뀌어 표의 'n만 옮긴 점수'가 나온다
    assert score(Q_TOY, K_TOY, M_TOY, n, THETA) == pytest.approx(n_only, abs=5e-5)


def test_half_layout_is_a_permutation_of_interleaved():
    x = np.random.default_rng(0).normal(size=(5, 8))
    pos, theta, order = np.arange(5), inv_freq(8), half_order(8)
    # Hugging Face의 rotate_half 배치는 칸 순서만 다를 뿐 같은 회전이다
    expected = rope_interleaved(x, pos, theta)[:, order]
    np.testing.assert_allclose(rope_half(x[:, order], pos, theta), expected, atol=1e-12)
    # 회전이므로 벡터의 길이는 그대로
    np.testing.assert_allclose(np.linalg.norm(expected, axis=1), np.linalg.norm(x, axis=1))
