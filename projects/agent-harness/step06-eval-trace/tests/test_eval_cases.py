"""글 「ADK eval을 통과하면 에이전트가 제대로 답했다고 할 수 있을까?」의 숫자.

다섯 경우 A~E의 tool 호출 점수(EXACT, IN_ORDER, ANY_ORDER), 답 점수, 기본 기준의 통과,
ROUGE가 쪼갠 낱말, 영어 답의 ROUGE-1, 세 턴 중 한 턴이 틀린 eval case의 평균을 지킨다.
"""

from __future__ import annotations

import pytest

from mini_agent.evalset import load_evalset
from mini_agent.scoring import (
    DEFAULT_CRITERIA,
    Match,
    rouge1,
    rouge_tokens,
    score_case,
    trajectory_match,
)
from mini_agent.trace import ToolUse
from mini_agent.weather_eval import (
    EXPECTED_ANSWER,
    THREE_TURNS,
    case_traces,
    get_weather,
    per_turn,
    run_turns,
)

SEOUL = ToolUse("get_weather", {"city": "Seoul"})
# 글의 표: 경우 → (EXACT, IN_ORDER, ANY_ORDER)
TOOL_TABLE = {
    "A": (1.0, 1.0, 1.0),
    "B": (0.0, 0.0, 0.0),
    "C": (0.0, 1.0, 1.0),
    "D": (0.0, 0.0, 0.0),
    "E": (1.0, 1.0, 1.0),
}
PASSED = {"A": True, "B": False, "C": False, "D": False, "E": True}


@pytest.fixture(scope="module")
def scored():
    """경우 글자(A~E) → 세 방식의 CaseResult."""
    case = load_evalset()["case_seoul"]
    out = {}
    for label, events in case_traces().items():
        uses, answers = per_turn(events)
        out[label[0]] = [score_case(case, uses, answers, m) for m in Match]
    return out


def test_evalset_reads_post_json():
    # 글의 EvalSet: 질문 하나, 기대한 호출 get_weather(city="Seoul"), 기대한 답.
    case = load_evalset()["case_seoul"]
    (inv,) = case.conversation
    assert inv.user == "서울 날씨 알려줘"
    assert inv.tool_uses == (SEOUL,)
    assert inv.final_response == EXPECTED_ANSWER == "서울은 18도, 부분적으로 흐림입니다."


def test_default_criteria():
    # ADK의 기본 기준: tool 호출 점수 1.0, 답 점수 0.8.
    assert DEFAULT_CRITERIA == {"tool_trajectory_avg_score": 1.0, "response_match_score": 0.8}


@pytest.mark.parametrize("case", list(TOOL_TABLE))
def test_tool_score_table(scored, case):
    # 글의 [1] 표: 경우마다 세 방식의 점수.
    assert tuple(r.tool_score for r in scored[case]) == TOOL_TABLE[case]


@pytest.mark.parametrize("case", list(PASSED))
def test_answer_score_is_one_and_pass(scored, case):
    # 글의 [2] 표: 답 점수는 다섯 경우 모두 1.000. 통과는 A와 E뿐이고, 틀린 답의 E가 통과한다.
    exact = scored[case][0]
    assert exact.response_score == 1.0
    assert exact.passed is PASSED[case]


def test_lowercase_argument_is_a_different_call():
    # B: 날씨 API는 소문자도 받아 같은 결과를 내지만, 채점기는 다른 호출로 본다.
    assert get_weather("seoul") == get_weather("Seoul")
    lower = [ToolUse("get_weather", {"city": "seoul"})]
    assert not any(trajectory_match([SEOUL], lower, m) for m in Match)


def test_in_order_allows_extra_but_keeps_order():
    # IN_ORDER는 사이에 낀 호출을 봐 주지만 차례가 바뀌면 0이다. ANY_ORDER는 차례도 보지 않는다.
    loc = ToolUse("get_location", {})
    busan = ToolUse("get_weather", {"city": "Busan"})
    assert trajectory_match([SEOUL, busan], [SEOUL, loc, busan], Match.IN_ORDER)
    assert not trajectory_match([SEOUL, busan], [busan, SEOUL], Match.IN_ORDER)
    assert trajectory_match([SEOUL, busan], [busan, SEOUL], Match.ANY_ORDER)
    # 같은 호출을 두 번 기대하면 두 번 있어야 한다.
    assert not trajectory_match([SEOUL, SEOUL], [SEOUL], Match.ANY_ORDER)


def test_rouge_tokens_drop_korean():
    # 글의 [3]: 한국어 문장 셋은 모두 '18' 하나만 남는다.
    for text in (
        EXPECTED_ANSWER,
        "지금 서울은 18도이고 부분적으로 흐립니다.",
        "부산은 18도, 맑음입니다.",
    ):
        assert rouge_tokens(text) == ["18"]
    # 영어 문장은 낱말이 남는다. 실제 tokenizer는 여기에 stemmer를 더 건다(degre, partli, cloudi).
    english = rouge_tokens("Seoul is 18 degrees and partly cloudy.")
    assert english == ["seoul", "is", "18", "degrees", "and", "partly", "cloudy"]
    # 한국어 답에 든 영문자는 남는다(FACTCHECK-2: "숫자와 영문자만 비교한다").
    assert rouge_tokens("서울(Seoul)은 18도, 바람 3km") == ["seoul", "18", "3km"]


def test_english_rouge1():
    # 글의 [4]: 뜻이 같은 답 0.750, 도시와 날씨가 틀린 답 0.615. 둘 다 기준 0.8 아래다.
    ref = "Seoul is 18 degrees and partly cloudy."
    same = rouge1(ref, "It is 18 degrees in Seoul, partly cloudy now.")
    wrong = rouge1(ref, "Busan is 18 degrees and sunny.")
    assert (round(same.precision, 3), round(same.recall, 3), round(same.f, 3)) == (
        0.667,
        0.857,
        0.75,
    )
    assert (round(wrong.precision, 3), round(wrong.recall, 3), round(wrong.f, 3)) == (
        0.667,
        0.571,
        0.615,
    )


def test_three_turns_one_wrong_fails():
    # 글의 [5]: 턴별 [1, 0, 1], 평균 0.667, 기준 1.0에 못 미쳐 실패.
    _runs, events = run_turns(THREE_TURNS, "three")
    uses, answers = per_turn(events)
    result = score_case(load_evalset()["case_three_cities"], uses, answers)
    assert result.tool_per_turn == (1.0, 0.0, 1.0)
    assert round(result.tool_score, 3) == 0.667
    assert not result.passed


def test_score_case_rejects_turn_count_mismatch():
    # 턴 수가 다르면 채점하지 않는다. 짧은 쪽에 맞춰 자르면 빠진 턴이 조용히 사라진다.
    case = load_evalset()["case_three_cities"]
    with pytest.raises(ValueError):
        score_case(case, [[SEOUL]], [EXPECTED_ANSWER])
