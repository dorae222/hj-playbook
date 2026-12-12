"""글 「다음 token은 어떻게 고를까? (greedy, temperature, top-k, top-p)」의 숫자를 지킨다."""

import numpy as np
import pytest
from real_lm_head import hf_warp
from sampling import DRAW_SETTINGS, LOGITS, Setting, draw_counts, greedy, kept, shape, softmax


def test_temperature_table():
    # 글의 [1]: T 0.5, 1, 2의 확률
    expected = {
        0.5: [0.704, 0.259, 0.035, 0.002],
        1.0: [0.532, 0.323, 0.119, 0.026],
        2.0: [0.404, 0.315, 0.191, 0.090],
    }
    for t, row in expected.items():
        q = shape(LOGITS, Setting(t))
        np.testing.assert_allclose(q, row, atol=5e-4)
        assert kept(q) == 4  # temperature만으로는 꼬리가 0이 되지 않는다


def test_greedy_ignores_temperature():
    # greedy는 T와 상관없이 "라면"(0번), T를 0에 가깝게 내리면 sampling도 greedy와 같다
    assert {greedy(LOGITS / t) for t in (0.5, 1.0, 2.0)} == {0}
    np.testing.assert_allclose(shape(LOGITS, Setting(0.01)), [1, 0, 0, 0], atol=1e-12)


def test_top_k_and_top_p_table():
    # 글의 [2]: top-k 2와 top-p 0.8은 같은 두 개, top-p 0.9는 세 개
    np.testing.assert_allclose(shape(LOGITS, Setting(top_k=2)), [0.622, 0.378, 0, 0], atol=5e-4)
    np.testing.assert_allclose(shape(LOGITS, Setting(top_p=0.8)), [0.622, 0.378, 0, 0], atol=5e-4)
    q = shape(LOGITS, Setting(top_p=0.9))
    np.testing.assert_allclose(q, [0.547, 0.331, 0.122, 0], atol=5e-4)
    # 남긴 token끼리 다시 정규화해 합이 1이다
    assert q.sum() == pytest.approx(1.0)


def test_cumulative():
    # 글의 [2] 마지막 줄: T = 1 누적 확률 0.532, 0.855, 0.974, 1.000
    cum = np.cumsum(np.sort(softmax(LOGITS))[::-1])
    np.testing.assert_allclose(cum, [0.532, 0.855, 0.974, 1.0], atol=5e-4)


def test_top_p_adapts_to_temperature():
    # 글의 [3]: 같은 top-p 0.9인데 T 0.5, 1, 2에서 남는 token 2, 3, 3개
    qs = [shape(LOGITS, Setting(t, top_p=0.9)) for t in (0.5, 1.0, 2.0)]
    assert [kept(q) for q in qs] == [2, 3, 3]
    np.testing.assert_allclose(qs[0], [0.731, 0.269, 0, 0], atol=5e-4)
    np.testing.assert_allclose(qs[2], [0.444, 0.346, 0.210, 0], atol=5e-4)
    # top-k는 T와 상관없이 늘 k개
    assert {kept(shape(LOGITS, Setting(t, top_k=2))) for t in (0.5, 1.0, 2.0)} == {2}


def test_top_k_then_top_p_order():
    # HF는 top-k로 남은 것끼리 다시 정규화한 뒤 누적한다: T 1, k 2, p 0.6이면 0.622 >= 0.6이라 1개
    assert kept(shape(LOGITS, Setting(1.0, top_k=2, top_p=0.6))) == 1
    # 다시 정규화하지 않고 원래 누적(0.532 < 0.6)으로 자르면 2개가 남았을 것이다
    assert int(np.searchsorted(np.cumsum(np.sort(softmax(LOGITS))[::-1]), 0.6) + 1) == 2


@pytest.mark.parametrize(
    "s",
    [Setting(0.5), Setting(2.0, top_k=3), Setting(1.0, top_p=0.9), Setting(1.0, 2, 0.6)],
)
def test_matches_hf_warpers(s):
    # numpy의 shape와 Hugging Face의 Temperature/TopK/TopP warper가 같은 확률을 낸다
    np.testing.assert_allclose(shape(LOGITS, s), hf_warp(LOGITS, s), atol=1e-12)


def test_draw_counts():
    counts = draw_counts(LOGITS, DRAW_SETTINGS)
    # 글의 코드(sampling.out)의 [4] 표: seed 0으로 10,000번
    # 왜 이 값이 고정되는가: numpy Generator(PCG64)의 choice가 같은 난수를 같은 순서로 쓴다
    expected = [
        [10000, 0, 0, 0],
        [5292, 3277, 1168, 263],
        [7001, 2636, 351, 12],
        [4041, 3167, 1924, 868],
        [6189, 3811, 0, 0],
        [5474, 3304, 1222, 0],
    ]
    assert [c.tolist() for c in counts] == expected
