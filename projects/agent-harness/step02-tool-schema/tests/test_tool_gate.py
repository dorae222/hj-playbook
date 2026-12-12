"""execute의 두 문(이름, 인자)과 글 「ReAct에서 도구가 예외를 던지면 그 예외는 어디로 갈까?」의 예."""

import pytest

from mini_agent.labels import (
    ANSWER,
    BROKEN_MAX_TURNS,
    GLOSSARY,
    Calls,
    error_count,
    glossary_tool,
    run_broken,
    run_label,
)
from mini_agent.messages import ToolCall
from mini_agent.scenarios import order_tools
from mini_agent.tools import execute

ENUM_ERROR = (
    "Error: invalid arguments for label_glossary: "
    "label: '코스피' is not one of ['IT과학', '경제', '사회', '생활문화', '세계', '스포츠', '정치']"
)


def _first_observation(script: str, strict: bool) -> tuple[str, list]:
    result, calls = run_label(script, strict)
    return result.tool_runs[0].result.content, calls.args


def test_loose_tool_lets_bad_value_reach_the_function():
    # DSPy와 같은 자리: 검사가 없으니 "코스피"가 함수까지 가서 ValueError가 되고 observation으로 돌아온다.
    obs, args = _first_observation("bad_value", strict=False)
    assert obs == "Execution error in label_glossary: ValueError: 후보 라벨이 아니다: 코스피"
    assert args == [{"label": "코스피"}, {"label": "경제"}]


def test_strict_tool_stops_bad_value_before_the_function():
    # enum이 먼저 막는다. 함수는 고친 "경제" 한 번만 불린다.
    obs, args = _first_observation("bad_value", strict=True)
    assert obs == ENUM_ERROR
    assert args == [{"label": "경제"}]


def test_loose_tool_lets_wrong_key_reach_the_function():
    # 키가 틀린 {"name": "경제"}도 함수 호출까지 가서 TypeError가 된다. 인자를 잇는 단계에서 실패하므로
    # 함수 몸은 고친 호출에서 한 번만 돈다. 검사 없이는 이런 실패를 함수가 떠안는다.
    obs, args = _first_observation("bad_key", strict=False)
    assert obs.startswith("Execution error in label_glossary: TypeError:")
    assert "unexpected keyword argument 'name'" in obs
    assert args == [{"label": "경제"}]


def test_strict_tool_names_both_problems_of_wrong_key():
    # strict는 모르는 키와 빠진 키를 함께 알려 준다.
    obs, _ = _first_observation("bad_key", strict=True)
    assert obs == (
        "Error: invalid arguments for label_glossary: unexpected argument 'name'; missing required argument 'label'"
    )


def test_unknown_tool_name_is_an_observation_not_a_crash():
    # DSPy는 없는 이름에서 AdapterParseError로 멈춘다. 여기서는 있는 이름을 알려 주고 loop가 이어진다.
    result, _ = run_label("bad_name", strict=True)
    assert (
        result.tool_runs[0].result.content
        == "Error: unknown tool 'label_lookup'. Available tools: label_glossary"
    )
    assert result.answer == ANSWER


@pytest.mark.parametrize("script", ["bad_value", "bad_key", "bad_name"])
@pytest.mark.parametrize("strict", [False, True])
def test_every_script_recovers_on_second_call(script, strict):
    # 어느 경우든 모델이 둘째 호출에서 고쳐 "경제"로 답한다. 모델 호출은 3번, 실패한 결과는 1개.
    result, _ = run_label(script, strict)
    assert result.answer == ANSWER
    assert len(result.calls) == 3
    assert error_count(result) == 1
    assert result.tool_runs[1].result.content == GLOSSARY["경제"]


def test_broken_tool_fails_every_turn_and_answer_stays_empty():
    # 글: max_iters=3에서 세 step 모두 RuntimeError. DSPy는 그래도 category='경제'를 돌려줬다.
    # 여기서는 답이 없고(None) 멈춘 까닭이 남는다. 실패 수는 trace에서 센다.
    result, calls = run_broken()
    assert result.answer is None
    assert result.stopped == f"max_turns={BROKEN_MAX_TURNS}"
    assert len(result.calls) == BROKEN_MAX_TURNS == 3
    assert error_count(result) == 3
    assert len(calls.args) == 3
    assert {r.result.content for r in result.tool_runs} == {
        "Execution error in broken_tool: RuntimeError: 도구 안에서 일부러 던진 예외"
    }


def test_order_tools_reject_string_order_id():
    # step01의 주문 tool에도 schema가 붙었다. "1042"처럼 글자로 온 번호는 함수 앞에서 걸린다.
    msg = execute(ToolCall("c-1", "get_order", {"order_id": "1042"}), order_tools())
    assert (
        msg.content == "Error: invalid arguments for get_order: order_id: expected integer, got str"
    )


def test_to_openai_puts_schema_under_parameters():
    # API의 tools 인자 꼴. 키 순서는 template이 JSON으로 옮길 때 그대로 남아 token 수에 영향을 준다.
    spec = glossary_tool(True, Calls()).to_openai()
    assert list(spec) == ["type", "function"]
    assert list(spec["function"]) == ["name", "description", "parameters"]


def test_loose_tool_schema_accepts_any_object():
    # parameters를 주지 않으면 DSPy의 next_tool_args와 같은 schema를 쓴다.
    spec = glossary_tool(False, Calls()).to_openai()
    assert spec["function"]["parameters"] == {"type": "object", "additionalProperties": True}


def test_strict_schema_costs_prompt_tokens_every_call():
    # 잰 값(Qwen3 tokenizer): strict는 enum과 required 때문에 첫 호출이 49 token 길다.
    # 둘째 호출부터는 후보 일곱 개를 적은 오류 문장까지 남아 74 token 차이가 난다.
    strict = run_label("bad_value", strict=True)[0].prompt_tokens
    loose = run_label("bad_value", strict=False)[0].prompt_tokens
    assert strict == [292, 376, 433] and loose == [243, 302, 359]
    assert [s - lo for s, lo in zip(strict, loose, strict=True)] == [49, 74, 74]
