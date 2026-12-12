"""글 「성공률이 같은 두 agent는 똑같이 믿고 맡길 수 있을까?」의 숫자."""

from __future__ import annotations

import pytest

from mini_agent.passk import (
    AGENT_A,
    AGENT_B,
    TAU_GPT4O_PASS1,
    TAU_GPT4O_PASS8_BELOW,
    TRIALS,
    mean_pass_at_k,
    mean_pass_hat_k,
    pass_hat_k,
    table,
    uniform_pass_k,
)

# 글의 pass_k.out: k → (A의 pass^k, B의 pass^k, A의 pass@k, B의 pass@k), 넷째 자리까지
POST_TABLE = {
    1: (0.5, 0.5, 0.5, 0.5),
    2: (0.2143, 0.5, 0.7857, 0.5),
    3: (0.0714, 0.5, 0.9286, 0.5),
    4: (0.0143, 0.5, 0.9857, 0.5),
    5: (0.0, 0.5, 1.0, 0.5),
    8: (0.0, 0.5, 1.0, 0.5),
}


def test_same_total_successes():
    # 두 agent 모두 trial 32번 중 16번 성공했다.
    assert sum(AGENT_A) == sum(AGENT_B) == 16
    assert len(AGENT_A) * TRIALS == 32


@pytest.mark.parametrize("k", list(POST_TABLE))
def test_post_table(k):
    # 글의 표. pass^k에서 A는 떨어지고 B는 0.5에 머문다. pass@k에서는 거꾸로 A가 1까지 오른다.
    row = table()[k - 1]
    assert row[0] == k
    assert tuple(round(v, 4) for v in row[1:]) == POST_TABLE[k]


def test_hand_calculation():
    # 글의 손계산: C(4,2)/C(8,2) = 6/28, C(4,4)/C(8,4) = 1/70, 5번부터는 0.
    assert pass_hat_k(8, 4, 2) == pytest.approx(6 / 28)
    assert pass_hat_k(8, 4, 4) == pytest.approx(1 / 70)
    assert pass_hat_k(8, 4, 5) == 0


def test_k1_is_the_same_for_both_measures():
    # k = 1이면 pass^1 = pass@1 = 성공률. 리더보드는 대개 이 값을 낸다.
    for agent in (AGENT_A, AGENT_B):
        assert mean_pass_hat_k(agent, TRIALS, 1) == mean_pass_at_k(agent, TRIALS, 1) == 0.5


def test_tau_bench_uniform_baseline():
    # 모든 과제가 0.612라면 pass^8 = 0.612^8 = 0.0197. 논문의 실제 값(25% 아래)보다 훨씬 낮다.
    assert round(uniform_pass_k(TAU_GPT4O_PASS1, 8), 4) == 0.0197
    assert uniform_pass_k(TAU_GPT4O_PASS1, 8) < TAU_GPT4O_PASS8_BELOW


def test_pass_hat_k_rejects_bad_counts():
    # 성공 횟수가 trial 수보다 많거나 k가 범위 밖이면 계산하지 않는다.
    with pytest.raises(ValueError):
        pass_hat_k(8, 9, 1)
    with pytest.raises(ValueError):
        pass_hat_k(8, 4, 0)
