"""ReAct와 ReWOO, Plan-and-Execute의 호출 수와 입력 token.

숫자는 「계획을 먼저 세우고 실행하면 무엇이 달라질까? (Plan-and-Solve와 ReWOO)」의 표와 같다.
token은 tiktoken o200k_base로 잰 표(data/tokens.json)에서 찾는다.
"""

from __future__ import annotations

import pytest

from mini_agent.plan import (
    fruit_actor,
    fruit_planner,
    planner_head,
    react_head,
    run_react,
    run_rewoo,
    worker,
)
from mini_agent.plan_compare import (
    PS_ERROR_TABLE,
    REWOO_PAPER_STEPS,
    REWOO_PAPER_TOKENS,
    SCALE_SIZES,
    repeated_head,
    run_plan_execute,
    scale_row,
    sold_out_rewoo,
)
from mini_agent.shop import SHOP_PRICES, calculator, parse_items, question, shop_tools
from mini_agent.textloop import o200k

COUNT = o200k()


def test_question_and_tools() -> None:
    assert question(2) == "질문: 사과 3개와 배 2개를 사면 모두 얼마인가?\n", "글의 예제 질문"
    assert question(3) == "질문: 사과 3개, 배 2개, 귤 1개를 사면 모두 얼마인가?\n", "셋부터는 쉼표"
    assert parse_items(question(3)) == [("사과", 3), ("배", 2), ("귤", 1)], "질문에서 과일과 개수"
    assert calculator("3*1200 + 2*2500") == "8600", "정답 8600원"
    with pytest.raises(ValueError, match=r"2\*품절"):
        calculator("3*1200 + 2*품절")  # 숫자가 아닌 글자는 계산하지 않는다


def test_react_trace_matches_post() -> None:
    run = run_react(2, COUNT)
    assert run.answer == "8600원", "Finish의 답"
    assert run.prompt_tokens == [266, 296, 324, 364], "호출마다의 입력 token(글의 표)"
    assert sum(run.prompt_tokens) == 1250, "ReAct 입력 합"
    assert [c.output_tokens for c in run.calls] == [22, 20, 32, 21], "호출마다의 출력 token"
    assert "Action 3: Calculator[3*1200 + 2*2500]\nObservation 3: 8600\n" in run.scratch, (
        "관측 값으로 식을 만든다"
    )


def test_react_rereads_head() -> None:
    head, again, share = repeated_head(2, COUNT)
    assert head == COUNT(react_head(2)) == 266, "첫 호출의 입력은 머리뿐이다"
    assert again == 266 * 4 == 1064, "머리를 네 번 읽는다"
    assert round(share * 100, 1) == 85.1, "입력의 85.1%가 같은 머리의 반복"


def test_fruit_actor_ignores_exemplar() -> None:
    # 예시의 "Observation 1: 800"을 세면 첫 step부터 공책 값을 찾으러 간다.
    first = fruit_actor(react_head(2))
    assert first == "Thought 1: 사과 한 개 값을 알아야 한다.\nAction 1: Price[사과]\n", (
        "예시 뒤 질문부터 읽는다"
    )


def test_rewoo_matches_post() -> None:
    run = run_rewoo(2, COUNT)
    assert run.prompt_tokens == [238, 146], "Planner 238, Solver 146"
    assert sum(run.prompt_tokens) == 384, "ReWOO 입력 합"
    assert [c.output_tokens for c in run.calls] == [68, 8], "계획 68, 답 8"
    assert run.evidence == {"#E1": "1200", "#E2": "2500", "#E3": "8600"}, "Worker가 #E를 채운다"
    assert run.answer == "모두 8600원이다.\n", "Solver의 답"
    assert COUNT(planner_head(2)) == 238, "Planner는 예시를 한 번만 읽는다"


@pytest.mark.parametrize(
    ("n", "react", "rewoo", "ratio"),
    [(2, (4, 1250), (2, 384), 3.26), (3, (5, 1667), (2, 429), 3.89),
     (5, (7, 2636), (2, 524), 5.03), (10, (12, 5780), (2, 752), 7.69)],
)  # fmt: skip
def test_scale_table(n: int, react: tuple[int, int], rewoo: tuple[int, int], ratio: float) -> None:
    row = scale_row(n, COUNT)
    assert row.tool_calls == n + 1, "도구 호출 = 과일 종류 + Calculator"
    assert (row.react_calls, row.react_tokens) == react, "ReAct 호출 수 / 입력 token(글의 표)"
    assert (row.rewoo_calls, row.rewoo_tokens) == rewoo, "ReWOO는 늘 두 번 호출"
    assert round(row.ratio, 2) == ratio, "배율"


def test_scale_sizes_are_posts() -> None:
    assert SCALE_SIZES == (2, 3, 5, 10), "글의 표에 쓴 과일 종류 수"


def test_worker_replaces_long_variables() -> None:
    # 과일 10종이면 #E1과 #E10이 함께 있다. #E1을 먼저 바꿔도 #E10이 깨지면 안 된다.
    evidence = worker(fruit_planner(planner_head(10)), shop_tools())
    assert evidence["#E10"] == str(SHOP_PRICES["수박"]), "#E10은 수박 값"
    assert evidence["#E11"] == "34300", "3*1200 + 2*2500 + 나머지 여덟 종 한 개씩(25700)"


def test_sold_out_breaks_rewoo() -> None:
    assert sold_out_rewoo() == "3*1200 + 2*품절", "계획에 없던 품절에서 Worker가 멈춘다(글의 출력)"


def test_plan_execute_replans() -> None:
    normal = run_plan_execute()
    assert len(normal.calls) == 1 + 3 * (2 + 1) == 10, "계획 1 + 단계 셋 x (실행 2 + 다시 보기 1)"
    assert normal.answer == "8600원", "품절이 없으면 정답"
    broken = run_plan_execute({**SHOP_PRICES, "배": None})
    assert len(broken.calls) == 10, "품절이어도 호출 수는 같다"
    assert broken.done[-1] == ("사과 3개 값만 계산하고 배는 품절이라고 알린다", "3600"), (
        "남은 계획을 고쳐 쓴다"
    )
    assert broken.answer == "3600원 (배는 품절)", "품절을 알리며 끝낸다"
    assert len(normal.calls) > len(run_react(2, COUNT).calls), "ReAct의 네 번보다 많다"


def test_paper_numbers() -> None:
    react, rewoo = REWOO_PAPER_TOKENS["ReAct"], REWOO_PAPER_TOKENS["ReWOO"]
    assert round(react / rewoo, 2) == 4.93, "ReWOO Table 2: 약 4.9배"
    assert REWOO_PAPER_STEPS == {"ReAct": 4.97, "ReWOO": 4.45}, "step 수는 비슷하다"
    cot, ps = PS_ERROR_TABLE["Zero-shot CoT"], PS_ERROR_TABLE["PS"]
    assert cot[0] == sum(cot[1:]) and ps[0] == sum(ps[1:]), "틀린 문제 = 세 원인의 합"
    assert cot[2] - ps[2] == 2 and cot[3] - ps[3] == 1, (
        "빠뜨린 단계는 2개, 잘못 이해함은 1개 줄었다"
    )
