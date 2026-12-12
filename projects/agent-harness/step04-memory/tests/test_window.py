"""한도를 넘을 때. 글의 셈(72)과 실제 렌더(76)를 둘 다 지키고, 실제 한도의 217턴과 1091턴을 지킨다."""

from __future__ import annotations

from mini_agent.messages import system, user
from mini_agent.session import BASE_SYSTEM, S1_TURNS, contains, s1_messages
from mini_agent.tokens import TokenTable
from mini_agent.window import (
    DEMO_WINDOW,
    QWEN3_8B_MAX_POSITION,
    QWEN3_8B_OUTPUT_RESERVE,
    QWEN3_8B_PROMPT_BUDGET,
    compact_oldest,
    estimate_without_turns,
    generation_prompt_cost,
    mean_turn_cost,
    message_costs,
    split_turns,
    truncate_oldest,
    turns_that_fit,
)

COUNTER = TokenTable()
THIRD = [system(BASE_SYSTEM), *s1_messages(2), user(S1_TURNS[2][0])]


def test_message_costs_sum_to_render() -> None:
    costs = message_costs(THIRD, COUNTER)
    assert costs == [16, 14, 27, 11, 23, 15], "메시지별 token(앞뒤 렌더 차이)"
    assert generation_prompt_cost(COUNTER) == 7, "assistant 차례 표시와 빈 생각 블록"
    assert sum(costs) + 7 == COUNTER.count(THIRD) == 113, (
        "메시지별 수와 generation prompt의 합은 렌더 전체와 같다"
    )


def test_post_estimate_without_first_turn() -> None:
    costs = message_costs(THIRD, COUNTER)
    assert costs[1] + costs[2] == 41, "글의 '뺀 token: 41'"
    assert estimate_without_turns(THIRD, 1, COUNTER) == 72, "글의 셈: 113 - 41 = 72"


def test_real_truncation_differs_by_think_block() -> None:
    f = truncate_oldest(THIRD, DEMO_WINDOW, COUNTER)
    assert (f.before, f.after) == (113, 76), "실제로 자른 목록을 렌더하면 76(글의 72보다 4 많다)"
    assert [t[0].content for t in f.dropped] == [S1_TURNS[0][0]], "가장 오래된 턴 하나만 뺀다"
    assert f.after <= DEMO_WINDOW, "자른 뒤에는 한도 안에 든다"
    assert not contains(f.messages, "마포구"), "truncation 뒤에는 사는 곳을 모른다"
    assert contains(f.messages, "두 마리"), "둘째 턴은 남는다"


def test_no_cut_when_it_fits() -> None:
    two = [*THIRD[:3], THIRD[-1]]
    f = truncate_oldest(two, DEMO_WINDOW, COUNTER)
    assert f.dropped == [] and f.after == f.before, "한도 안이면 아무것도 빼지 않는다"


def test_compaction_keeps_fact_at_extra_call() -> None:
    f = compact_oldest(THIRD, DEMO_WINDOW, COUNTER)
    assert (f.before, f.after) == (113, 93), "요약 한 줄을 남기면 93 token"
    assert (f.extra_calls, f.extra_tokens) == (1, 64), "요약에 호출 한 번, 입력 64 token이 더 든다"
    assert contains(f.messages, "마포구") and contains(f.messages, "두 마리"), (
        "두 사실이 모두 남는다"
    )
    assert f.messages[0].role == "system", "요약은 system 메시지에 붙는다"


def test_split_turns_shape() -> None:
    head, turns, question = split_turns(THIRD)
    assert head.role == "system" and question.content == S1_TURNS[2][0], (
        "앞은 system, 끝은 답이 없는 질문"
    )
    assert len(turns) == 2, "사이에는 끝난 턴 두 개"


def test_turns_that_fit_qwen3_8b() -> None:
    fixed = COUNTER.count([system(BASE_SYSTEM)])
    per_turn = mean_turn_cost(THIRD, COUNTER)
    assert fixed == 23, "system 하나와 generation prompt"
    assert per_turn == 37.5, "글의 턴 평균 37.5 = (41 + 34) / 2"
    assert QWEN3_8B_MAX_POSITION == QWEN3_8B_OUTPUT_RESERVE + QWEN3_8B_PROMPT_BUDGET, (
        "model card의 나눔"
    )
    assert turns_that_fit(QWEN3_8B_PROMPT_BUDGET, fixed, per_turn) == 217, (
        "글: 입력 자리 8,192에 217턴"
    )
    assert turns_that_fit(QWEN3_8B_MAX_POSITION, fixed, per_turn) == 1091, (
        "글: 40,960 전부면 1,091턴"
    )
