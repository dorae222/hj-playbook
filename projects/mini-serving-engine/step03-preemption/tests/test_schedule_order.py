"""budget 8에 요청 넷인 글의 예제를 step마다 맞춰 본다.

글: "vLLM scheduler는 한 step에 token을 어떻게 나눌까? (scheduler.py의 schedule 읽기)"
처음 상태: running A, B(prompt 4 token, 첫 출력 token까지 냄), waiting C(prompt 10), D(prompt 3).
"""

import pytest

from mini_engine.scenarios import kv_tokens_after, make_example_core, run_steps


@pytest.fixture
def four_steps():
    """기본 설정(budget 8, chunked prefill 켬, threshold 0)으로 4 step을 돈 기록."""
    return run_steps(make_example_core(), 4)


def test_step_by_step_split(four_steps):
    plans = [r.num_scheduled_tokens for r in four_steps]
    # 글의 step 1: A, B가 하나씩 먼저 받고 C가 남은 6개를 받는다. D는 기다린다.
    assert plans[0] == {"A": 1, "B": 1, "C": 6}
    # 글의 step 2: C가 남은 4개, D가 마지막 2개를 받는다.
    assert plans[1] == {"A": 1, "B": 1, "C": 4, "D": 2}
    # 글의 step 3, 4: 넷 모두 하나씩. 합 4라 budget 8 가운데 4가 남는다.
    assert plans[2] == plans[3] == {"A": 1, "B": 1, "C": 1, "D": 1}
    assert 8 - sum(plans[2].values()) == 4


def test_first_token_steps(four_steps):
    first = {n: next(r.step for r in four_steps if r.new_token_ids.get(n)) for n in "CD"}
    # 글: C는 step 2에서 prompt를 다 계산하고 첫 token을 낸다. D는 step 3에서 낸다.
    assert first == {"C": 2, "D": 3}


def test_kv_tokens_after_each_step(four_steps):
    # 글: step 1 뒤 16, step 2 뒤 24(A, B 6씩, C 10, D 2), step 3 뒤 28, step 4 뒤 32.
    assert [kv_tokens_after(r) for r in four_steps] == [16, 24, 28, 32]


def test_running_order_is_admission_order():
    core = make_example_core()
    run_steps(core, 4)
    # 글: waiting에서 나온 요청은 running 맨 뒤에 붙는다. 4 step 뒤 순서는 A B C D, 맨 뒤는 D.
    assert [r.request_id for r in core.scheduler.running] == ["A", "B", "C", "D"]


def test_same_subtraction_is_prefill_or_decode(four_steps):
    step2 = four_steps[1]
    # 글: 같은 뺄셈(쌓인 token 수 - 계산을 마친 수)이 A에게는 1(decode), C에게는 4(prefill 나머지)다.
    assert step2.num_scheduled_tokens["A"] == 1
    assert step2.num_scheduled_tokens["C"] == 4


@pytest.mark.parametrize(
    ("budget", "step1", "first_c", "first_d"),
    [
        # 글의 "budget을 바꾸면" 표. 열: step 1의 나눔, C 첫 token step, D 첫 token step.
        (4, {"A": 1, "B": 1, "C": 2}, 5, 8),
        (6, {"A": 1, "B": 1, "C": 4}, 3, 4),
        (8, {"A": 1, "B": 1, "C": 6}, 2, 3),
        (12, {"A": 1, "B": 1, "C": 10}, 1, 2),
        # budget 16이면 넷 모두 step 1에 들어간다. 합 15.
        (16, {"A": 1, "B": 1, "C": 10, "D": 3}, 1, 1),
    ],
)
def test_budget_table(budget, step1, first_c, first_d):
    records = run_steps(make_example_core(budget), 12)
    first = {n: next(r.step for r in records if r.new_token_ids.get(n)) for n in "CD"}
    # 표의 "step 1의 나눔" 열.
    assert records[0].num_scheduled_tokens == step1
    # 표의 "C 첫 token step", "D 첫 token step" 열.
    assert first == {"C": first_c, "D": first_d}
