"""실행 기록을 trace 줄로 남기고, 그 줄만 읽어 tool 호출과 답을 다시 만드는지."""

from __future__ import annotations

from pathlib import Path

from mini_agent.trace import (
    CHAT,
    EXECUTE_TOOL,
    INPUT_TOKENS,
    INVOKE_AGENT,
    TOOL_ARGS,
    final_answer,
    read_jsonl,
    runs_of,
    tool_uses,
    usage,
    write_jsonl,
)
from mini_agent.weather_eval import EXPECTED_ANSWER, case_traces

CASE_C = "C 앞에 get_location 한 번 더"


def test_trace_order_for_case_c():
    # 차례: 호출마다 chat, 그 호출이 부른 tool마다 execute_tool, 맨 끝에 invoke_agent 한 줄.
    events = case_traces()[CASE_C]
    assert [e.operation for e in events] == [
        CHAT,
        EXECUTE_TOOL,
        CHAT,
        EXECUTE_TOOL,
        CHAT,
        INVOKE_AGENT,
    ]
    assert [e.turn for e in events] == [1, 1, 2, 2, 3, 3]
    assert events[-1].attrs["llm_calls"] == 3


def test_tool_uses_and_answer_come_from_trace():
    # 평가는 RunResult가 아니라 trace에서 tool 호출 목록과 답을 꺼낸다(ADK도 event에서 꺼낸다).
    events = case_traces()[CASE_C]
    assert [u.short() for u in tool_uses(events)] == ["get_location()", "get_weather(city=Seoul)"]
    assert final_answer(events) == EXPECTED_ANSWER


def test_usage_sums_chat_tokens():
    # chat 줄마다 Qwen3 template으로 잰 입력 token이 있다. 목록이 길어져 호출마다 는다.
    events = case_traces()[CASE_C]
    per_call = [e.attrs[INPUT_TOKENS] for e in events if e.operation == CHAT]
    assert per_call == sorted(per_call) and len(set(per_call)) == 3
    assert usage(events) == (sum(per_call), 0)  # 가짜 모델은 생성 token을 세지 않는다


def test_jsonl_round_trip(tmp_path: Path):
    # 파일 하나에 여러 실행을 이어 적고, run_id로 다시 가른다. 인자 dict도 그대로 돌아온다.
    path = tmp_path / "trace.jsonl"
    traces = case_traces()
    written = sum(write_jsonl(events, path) for events in traces.values())
    back = read_jsonl(path)
    assert len(back) == written == sum(len(v) for v in traces.values())
    assert list(runs_of(back)) == ["A#t1", "B#t1", "C#t1", "D#t1", "E#t1"]
    args = [e.attrs[TOOL_ARGS] for e in back if e.operation == EXECUTE_TOOL]
    assert {"city": "seoul"} in args  # 경우 B의 소문자 인자가 그대로 남는다


def test_no_tool_case_has_no_execute_tool_line():
    # 경우 D는 tool을 부르지 않았다. trace에 execute_tool 줄이 없다.
    events = case_traces()["D tool 없이 답만"]
    assert tool_uses(events) == []
    assert [e.operation for e in events] == [CHAT, INVOKE_AGENT]
