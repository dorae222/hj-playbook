"""attention.py가 두 글(Query·Key·Value, causal mask)의 장난감 숫자를 내는지 지킨다."""

import numpy as np
import torch
from attention import (
    PEEL,
    PIZZA,
    X,
    attention,
    causal_mask,
    project,
    replace_row,
    scores,
    self_attention,
)

LAST = 3  # '싶다'의 자리


def test_last_token_reads_all_from_post():
    q, k, v = project(X)
    # 글: '싶다'의 score는 [2, 1.5, 1.5, 2](내적 / sqrt(4))
    np.testing.assert_allclose(scores(q, k)[LAST], [2.0, 1.5, 1.5, 2.0])
    out, w = attention(q, k, v)
    # 글: weight 0.3112, 0.1888, 0.1888, 0.3112, 출력 (1, 0.7551, 0.6225, 1.1225)
    np.testing.assert_allclose(w[LAST], [0.3112, 0.1888, 0.1888, 0.3112], atol=5e-5)
    np.testing.assert_allclose(out[LAST], [1.0, 0.7551, 0.6225, 1.1225], atol=5e-5)


def test_pizza_changes_every_weight():
    out, w = self_attention(replace_row(X, 1, PIZZA))
    # 글: '피자를'로 바꾸면 weight 0.277, 0.277, 0.168, 0.277(합이 1이라 '나는' 몫도 준다)
    np.testing.assert_allclose(w[LAST], [0.2773, 0.2773, 0.1682, 0.2773], atol=5e-5)
    np.testing.assert_allclose(out[LAST], [1.277, 0.336, 0.555, 1.109], atol=5e-4)


def test_causal_outputs_from_post():
    out, w = self_attention(X, causal=True)
    # 글: '사과를' 행은 [0.6225, 0.3775, 0, 0]
    np.testing.assert_allclose(w[1], [0.6225, 0.3775, 0.0, 0.0], atol=5e-5)
    # 글: 네 token의 출력(mask 있음)
    expected = [
        [1, 0, 1, 1],
        [1, 0.7551, 0.6225, 1],
        [1, 1.0963, 0.4519, 0.7259],
        [1, 0.7551, 0.6225, 1.1225],
    ]
    np.testing.assert_allclose(out, expected, atol=5e-5)
    # 가린 칸(대각선 위)은 정확히 0
    assert not w[causal_mask(4)].any()


def test_peel_changes_only_later_tokens():
    peel = replace_row(X, 2, PEEL)
    diff = {
        c: np.abs(self_attention(peel, c)[0] - self_attention(X, c)[0]).max(axis=1)
        for c in (False, True)
    }
    # 글: mask 없음 0.2309, 0.3875, 0.3052, 0.1888 / mask 있음 0, 0, 0.4581, 0.1888
    np.testing.assert_allclose(diff[False], [0.2309, 0.3875, 0.3052, 0.1888], atol=5e-5)
    np.testing.assert_allclose(diff[True], [0.0, 0.0, 0.4581, 0.1888], atol=5e-5)


def test_one_pass_equals_prefixes():
    full, _ = self_attention(X, causal=True)
    # 글: 네 token을 한 번에 넣은 출력 = 앞 t개만 넣었을 때 마지막 token의 출력
    for t in range(1, 5):
        np.testing.assert_array_equal(self_attention(X[:t], causal=True)[0][-1], full[t - 1])


def test_big_negative_instead_of_inf():
    q, k, v = project(X)
    _, w = attention(q, k, v, causal_mask(4), fill=-10.0)
    # 글: -inf 대신 -10을 더하면 가린 칸의 weight 최댓값이 4.540e-05로 0이 아니다
    assert f"{w[causal_mask(4)].max():.3e}" == "4.540e-05"


def test_torch_sdpa_matches():
    q, k, v = (torch.from_numpy(a) for a in project(X))
    for causal in (False, True):
        ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal)
        # PyTorch의 fused 구현도 같은 값을 낸다
        np.testing.assert_allclose(ref.numpy(), self_attention(X, causal)[0], atol=1e-12)
