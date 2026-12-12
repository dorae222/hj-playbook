"""head 1개와 2개, repeat_kv, 비용 계산이 글 「head를 여러 개 두면 무엇이 달라질까? (Multi-Head Attention)」과 같은지 지킨다."""

import numpy as np
import pytest
from mha import K_TOY, Q_LAST, V_TOY, W_O, attend, attention_cost, gqa, multi_head, repeat_kv

PERM = [2, 1, 0, 3]  # 글: token 순서를 [사과를, 어제, 나는, 먹었다]로 바꾼다


def test_one_head():
    w, out = attend(Q_LAST, K_TOY, V_TOY)
    # 글: head 1개는 '나는'과 '사과를'에 0.44씩 나눠 준다
    np.testing.assert_allclose(w, [0.44, 0.06, 0.44, 0.06], atol=5e-3)
    # 글: 출력 (1.321, 0.5, 0.5, 1.321), W_O 뒤 (1.821, 1.821, 0.5, 1.321)
    np.testing.assert_allclose(out, [1.321, 0.5, 0.5, 1.321], atol=5e-4)
    np.testing.assert_allclose(out @ W_O, [1.821, 1.821, 0.5, 1.321], atol=5e-4)


def test_two_heads():
    concat, (w1, w2) = multi_head(Q_LAST, K_TOY, V_TOY, 2)
    # 글: head 1은 '나는'에, head 2는 '사과를'에 0.849를 준다
    np.testing.assert_allclose(w1, [0.849, 0.05, 0.05, 0.05], atol=5e-4)
    np.testing.assert_allclose(w2, [0.05, 0.05, 0.849, 0.05], atol=5e-4)
    # 글: 이어 붙인 값 (1.749, 0.1, 0.1, 1.749), W_O 뒤 (1.849, 1.849, 0.1, 1.749)
    np.testing.assert_allclose(concat, [1.749, 0.1, 0.1, 1.749], atol=5e-4)
    np.testing.assert_allclose(concat @ W_O, [1.849, 1.849, 0.1, 1.749], atol=5e-4)


def test_head_scores_add_up_and_order_does_not_matter():
    halves = [K_TOY[:, :2] @ Q_LAST[:2], K_TOY[:, 2:] @ Q_LAST[2:]]
    # 글: head 1의 내적 + head 2의 내적 = head 1개의 내적(4, 0, 4, 0)
    np.testing.assert_array_equal(halves[0] + halves[1], [4, 0, 4, 0])
    # 글: 위치 정보가 없는 예제에서는 token 순서를 바꿔도 이어 붙인 값이 같다
    np.testing.assert_allclose(
        multi_head(Q_LAST, K_TOY[PERM], V_TOY[PERM], 2)[0], multi_head(Q_LAST, K_TOY, V_TOY, 2)[0]
    )


def test_matches_torch_multihead():
    import torch

    mha = torch.nn.MultiheadAttention(
        embed_dim=4, num_heads=2, bias=False, batch_first=True, dtype=torch.float64
    )
    with torch.no_grad():
        mha.in_proj_weight.copy_(
            torch.eye(4).repeat(3, 1)
        )  # projection을 단위 행렬로: q, K, V가 그대로 들어간다
        mha.out_proj.weight.copy_(torch.tensor(W_O.T))  # nn.Linear는 x @ W.T
        out, _ = mha(
            torch.tensor(Q_LAST)[None, None], torch.tensor(K_TOY)[None], torch.tensor(V_TOY)[None]
        )
    # 글: PyTorch nn.MultiheadAttention(num_heads=2)도 (1.849, 1.849, 0.1, 1.749)
    np.testing.assert_allclose(
        out[0, 0].numpy(), multi_head(Q_LAST, K_TOY, V_TOY, 2)[0] @ W_O, atol=1e-12
    )


@pytest.mark.parametrize(
    "d_model, heads, tokens, params, mults",
    [(4, 1, 4, 64, 64), (4, 2, 4, 64, 64), (4, 4, 4, 64, 64), (512, 1, 100, 1_048_576, 5_120_000), (512, 32, 100, 1_048_576, 5_120_000)],
)  # fmt: skip
def test_cost_does_not_depend_on_heads(d_model, heads, tokens, params, mults):
    # 글의 비용 표: head 크기를 d_model / h로 두면 parameter와 내적 곱셈 수가 h와 상관없다
    assert attention_cost(d_model, heads, tokens) == (params, mults)


def test_repeat_kv_and_gqa():
    kv = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4)
    # repeat_kv는 KV head를 연달아 복사한다: [0, 0, 1, 1] (Hugging Face와 같은 순서)
    np.testing.assert_array_equal(repeat_kv(kv, 2)[:, 0, 0], [0, 0, 12, 12])
    rng = np.random.default_rng(0)
    q, k, v = rng.normal(size=(4, 3, 4)), rng.normal(size=(2, 3, 4)), rng.normal(size=(2, 3, 4))
    out, w = gqa(q, k, v)
    # Query head 3은 KV head 1(= 3 // 2)을 읽는다
    np.testing.assert_allclose(w[3], gqa(q[3:4], k[1:2], v[1:2])[1][0])
    # causal: 대각선 위 weight는 0
    assert out.shape == (3, 4, 4) and np.all(w[:, 0, 1:] == 0)
