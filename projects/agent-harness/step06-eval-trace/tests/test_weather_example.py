"""글 「Tool Calling은 모델 안에서 어떤 글자로 오갈까?」의 숫자와 한 바퀴."""

import pytest

from mini_agent.hermes import parse_none
from mini_agent.tokens import RECORD_ENV, MissingTokenCount, TokenTable
from mini_agent.weather import ANSWER, HARMONY_COMPLETION, prompt_tokens_table, run_weather


def test_qwen3_token_table_matches_post():
    # 글의 표(Qwen3 열): 질문만 11, tools 없이 23, tools를 넣고 204, tools가 더한 것 181.
    assert prompt_tokens_table() == {
        "question": 11,
        "no_tools": 23,
        "with_tools": 204,
        "added_by_tools": 181,
    }


def test_one_tool_costs_about_sixteen_questions():
    # 글: tool 하나가 질문의 16배쯤 되는 token을 더한다(181 / 11 = 16.5).
    t = prompt_tokens_table()
    assert round(t["added_by_tools"] / t["question"], 1) == 16.5


def test_full_round_trip_with_hermes_parser():
    # 첫 생성에서 호출 두 개, 결과 두 개를 붙여 둘째 생성에서 답. 모델 호출 2번.
    result = run_weather()
    assert result.answer == ANSWER
    assert result.tools_called() == ["get_weather", "get_weather"]
    assert [r.result.content for r in result.tool_runs] == [
        '{"city": "Seoul", "temp": 22, "unit": "celsius"}',
        '{"city": "Tokyo", "temp": 18, "unit": "celsius"}',
    ]


def test_first_call_prompt_is_204_and_generation_is_42():
    # 첫 호출의 입력은 글의 204 token, 생성은 42 token(멈춤 token 포함).
    result = run_weather()
    first = result.calls[0]
    assert first.prompt_tokens == 204
    assert first.completion_tokens == 42


def test_second_generation_is_52_tokens():
    # 글의 02 출력: 둘째 생성(답 문장과 멈춤 token)은 52 token.
    assert run_weather().completion_tokens == [42, 52]


def test_second_prompt_is_longer_by_calls_and_results():
    # 둘째 호출은 첫 호출의 prompt에 호출 글자와 결과 글자를 더한 것을 다시 읽는다.
    p = run_weather().prompt_tokens
    assert p[0] == 204 and p[1] > p[0]


def test_without_parser_the_calls_become_the_answer():
    # parser가 없으면 모델이 맞게 쓴 <tool_call> 글자가 그대로 답이 되고, tool은 하나도 돌지 않는다.
    result = run_weather(parser=parse_none)
    assert result.tools_called() == []
    assert result.answer is not None and result.answer.startswith("<tool_call>")
    assert len(result.calls) == 1


def test_harmony_text_with_hermes_parser_ends_as_210_char_answer():
    # 글: 짝이 안 맞는 parser는 호출을 0개 찾고, 210자 전체가 content로 남는다. loop는 그것을 답으로 읽는다.
    result = run_weather(harmony=True)
    assert result.tools_called() == []
    assert result.answer == HARMONY_COMPLETION and len(result.answer) == 210


def test_missing_text_is_loud(monkeypatch):
    # 표에 없는 글자는 0이 아니라 예외다. 글자를 바꾸면 다시 재야 한다는 것을 알게 한다.
    # 기록 모드가 켜져 있어도 이 테스트는 예외를 봐야 하므로 환경 변수를 지운다.
    monkeypatch.delenv(RECORD_ENV, raising=False)
    with pytest.raises(MissingTokenCount, match="measure_tokens.py"):
        TokenTable(table={"0000000000000000": 1}).count_text("표에 없는 글자")
