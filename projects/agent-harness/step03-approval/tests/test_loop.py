"""agent loop의 규칙: 언제 멈추고, tool 결과를 어떻게 붙이고, 목록을 어떻게 다루는지."""

import pytest

from mini_agent.llm import FakeLLM, NoRuleMatched, Rule, last
from mini_agent.loop import run_agent
from mini_agent.messages import Message, ToolCall, system, user
from mini_agent.tokens import AssumedCost
from mini_agent.tools import Tool, execute

COST = AssumedCost(system={"s": 10}, user=1, tool_call=1, tool_result={"echo": 1}, error_result=1)
ECHO = Tool("echo", "받은 글자를 그대로 돌려준다.", lambda text: text)


def _call_echo_once() -> list[Rule]:
    return [
        Rule(
            "처음엔 echo",
            lambda ms: last(ms).role == "user",
            lambda ms: ("", [("echo", {"text": "hi"})]),
        ),
        Rule("그다음 답", lambda ms: True, lambda ms: ("끝", [])),
    ]


def test_answer_without_tool_calls_stops_the_loop():
    llm = FakeLLM(_call_echo_once(), COST)
    run = run_agent(llm, [ECHO], [system("s"), user("q")])
    # tool을 한 번 부르고, 그 결과를 본 뒤 답했다. 모델 호출은 두 번이다.
    assert run.answer == "끝"
    assert len(run.calls) == 2
    # 목록: system, user, assistant(tool 호출), tool, assistant(답).
    assert [m.role for m in run.messages] == ["system", "user", "assistant", "tool", "assistant"]


def test_tool_result_points_to_its_call():
    llm = FakeLLM(_call_echo_once(), COST)
    run = run_agent(llm, [ECHO], [system("s"), user("q")])
    call = run.messages[2].tool_calls[0]
    result = run.messages[3]
    # tool 메시지의 tool_call_id가 assistant가 낸 호출의 id와 같아야 모델이 짝을 안다.
    assert result.tool_call_id == call.id == "c-1"
    assert result.content == "hi"


def test_input_list_is_not_mutated():
    start = [system("s"), user("q")]
    run_agent(FakeLLM(_call_echo_once(), COST), [ECHO], start)
    # loop는 복사본에 붙인다. 넘긴 목록을 다시 써도 안전하다.
    assert len(start) == 2


def test_each_call_rereads_whole_list():
    llm = FakeLLM(_call_echo_once(), COST)
    run = run_agent(llm, [ECHO], [system("s"), user("q")])
    # 둘째 호출의 입력 = 첫 호출 입력(11) + tool 호출(1) + tool 결과(1).
    assert run.prompt_tokens == [11, 13]


def test_max_turns_counts_model_calls():
    forever = [Rule("늘 echo", lambda ms: True, lambda ms: ("", [("echo", {"text": "x"})]))]
    run = run_agent(FakeLLM(forever, COST), [ECHO], [system("s"), user("q")], max_turns=3)
    # max_turns는 모델 호출 수다. 3번 부르고 답 없이 멈춘다.
    assert len(run.calls) == 3
    assert run.answer is None and run.stopped == "max_turns=3"


def test_unknown_tool_becomes_error_message():
    msg = execute(ToolCall("c-9", "nope", {}), [ECHO])
    # 없는 tool은 예외가 아니라 실패 메시지가 된다. 모델이 다시 고를 수 있다.
    assert msg.is_error and "unknown tool" in msg.content


def test_tool_exception_becomes_error_message():
    boom = Tool("boom", "늘 실패한다.", lambda: (_ for _ in ()).throw(ValueError("bad")))
    msg = execute(ToolCall("c-1", "boom", {}), [boom])
    # 예외 이름과 글자를 DSPy ReAct와 같은 문구로 보여 준다(step02에서 바꾼 문구).
    assert msg.is_error and msg.content == "Execution error in boom: ValueError: bad"


def test_fake_llm_is_deterministic():
    a = run_agent(FakeLLM(_call_echo_once(), COST), [ECHO], [system("s"), user("q")])
    b = run_agent(FakeLLM(_call_echo_once(), COST), [ECHO], [system("s"), user("q")])
    # 난수가 없다. 같은 목록에는 같은 응답, 같은 id가 나온다.
    assert a.messages == b.messages


def test_missing_rule_is_loud():
    llm = FakeLLM([], COST)
    # 응답 표에 맞는 줄이 없으면 조용히 넘어가지 않고 멈춘다.
    with pytest.raises(NoRuleMatched):
        run_agent(llm, [], [system("s"), user("q")])


def test_to_openai_serializes_arguments_as_json_string():
    m = Message("assistant", "", tool_calls=(ToolCall("c-1", "get_order", {"order_id": 1042}),))
    out = m.to_openai()
    # API는 arguments를 JSON 글자로 받는다.
    assert out["tool_calls"][0]["function"]["arguments"] == '{"order_id": 1042}'
