"""PI, NTK-aware, YaRN의 각도와 점수가 글 「학습한 길이보다 긴 문장은 어떻게 읽을까? (YaRN)」과 같은지 지킨다."""

import numpy as np
import pytest
from extend import (
    Extension,
    ntk_base,
    pi_theta,
    query_weights,
    ramp,
    wavelength,
    yarn_inv_temperature,
    yarn_theta,
)
from rope import K_TOY, Q_TOY, inv_freq, score

CFG = Extension()  # 글: d = 4, L = 256, s = 4, α = 1, β = 32


def test_angle_table():
    theta = inv_freq(CFG.d)
    # 글: 파장 6.28과 628.32 token, 학습 길이 안에서 40.744바퀴와 0.407바퀴
    np.testing.assert_allclose(wavelength(theta), [6.28, 628.32], atol=5e-3)
    np.testing.assert_allclose(CFG.train_len / wavelength(theta), [40.744, 0.407], atol=5e-4)
    # 글: γ는 빠른 쌍 1(그대로), 느린 쌍 0(PI처럼)
    np.testing.assert_array_equal(ramp(CFG), [1.0, 0.0])
    # 글: PI는 두 쌍 모두 1/4, YaRN은 느린 쌍만 1/4
    np.testing.assert_allclose(pi_theta(CFG), [0.25, 0.0025])
    np.testing.assert_allclose(yarn_theta(CFG), [1.0, 0.0025])
    # 글: NTK-aware의 새 base 160000. 가장 느린 쌍이 꼭 s배 느려진다
    assert ntk_base(CFG) == pytest.approx(160000.0)
    np.testing.assert_allclose(inv_freq(CFG.d, ntk_base(CFG)), [1.0, 0.0025])


@pytest.mark.parametrize(
    "m, n, rope, pi, yarn",
    [
        (3, 2, 3.4217, 3.2263, 3.3918),
        (3, 1, 2.5727, 3.3770, 2.5131),
        (3, 0, 1.2702, 3.4433, 1.1811),
        (1003, 3, -2.4650, 0.0621, 2.1809),
    ],
)
def test_score_table(m, n, rope, pi, yarn):
    got = [score(Q_TOY, K_TOY, m, n, t) for t in (inv_freq(CFG.d), pi_theta(CFG), yarn_theta(CFG))]
    # 글의 점수 표(거리 1, 2, 3, 1000). 거리 1000에서 RoPE만 학습 때 못 본 각도로 음수가 된다
    np.testing.assert_allclose(got, [rope, pi, yarn], atol=5e-5)


def test_yarn_is_still_relative():
    t = yarn_theta(CFG)
    # 글: YaRN도 회전이라 (3, 1)과 (1003, 1001)의 점수가 2.5131로 같다
    assert score(Q_TOY, K_TOY, 1003, 1001, t) == pytest.approx(2.5131, abs=5e-5)
    assert score(Q_TOY, K_TOY, 3, 1, t) == pytest.approx(score(Q_TOY, K_TOY, 1003, 1001, t))


def test_temperature():
    # 글: s = 4이면 √(1/t) = 1.1386, score에는 1/t = 1.2965. 논문의 예 s = 8은 1.2079
    assert yarn_inv_temperature(4.0) == pytest.approx(1.1386, abs=5e-5)
    assert yarn_inv_temperature(4.0) ** 2 == pytest.approx(1.2965, abs=5e-5)
    assert yarn_inv_temperature(8.0) == pytest.approx(1.2079, abs=5e-5)
    plain, h0 = query_weights(Q_TOY, K_TOY, 3, yarn_theta(CFG))
    sharp, h1 = query_weights(Q_TOY, K_TOY, 3, yarn_theta(CFG), yarn_inv_temperature(4.0) ** 2)
    # 글: 위치 3의 Query가 보는 weight. t를 넣으면 가장 큰 칸이 0.3574 -> 0.3876, 엔트로피 1.3184 -> 1.2816
    np.testing.assert_allclose(plain, [0.1183, 0.2304, 0.3574, 0.2939], atol=5e-5)
    np.testing.assert_allclose(sharp, [0.0925, 0.2193, 0.3876, 0.3007], atol=5e-5)
    assert (h0, h1) == pytest.approx((1.3184, 1.2816), abs=5e-5)
