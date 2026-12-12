"""글 「ADK eval을 통과하면 에이전트가 제대로 답했다고 할 수 있을까?」의 날씨 에이전트와 다섯 경우.

기대한 호출은 get_weather(city="Seoul") 하나, 기대한 답은 "서울은 18도, 부분적으로 흐림입니다."다.
다섯 경우는 정해 둔 응답으로 도는 가짜 모델이 만든다. 글처럼 LLM을 부르지 않는다.
- A 같은 호출, 말만 다름     - B 인자 소문자 seoul       - C 앞에 get_location 한 번 더
- D tool 없이 답만           - E tool은 맞고 틀린 답
경우마다 step01의 run_agent를 돌리고, 그 기록을 trace로 남긴 뒤, 평가는 trace에서 다시 읽는다.
턴이 세 번인 경우(서울, 부산, 대구)에서는 부산 턴의 인자만 "busan"으로 틀린다.

실제: 글은 google-adk 1.34.1의 채점 함수에 손으로 만든 Invocation을 넣었다. 여기서는 agent를 실제로
돌려 trace를 만드는 한 단계가 더 있다. 도구가 돌려주는 날씨 값(부산 21도, 대구 24도)은 이 단계가 정했다.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

from mini_agent.llm import FakeLLM, Rule
from mini_agent.loop import RunResult, run_agent
from mini_agent.messages import Message, system, user
from mini_agent.tokens import TokenTable
from mini_agent.tools import Tool
from mini_agent.trace import ToolUse, TraceEvent, final_answer, tool_uses, trace_run

SYSTEM = "너는 날씨를 알려 주는 agent다. get_weather로 날씨를 찾아 한 문장으로 답한다."
# 도시 영어 이름 → (섭씨 기온, 하늘). 서울 값은 글의 기대한 답에서 왔다.
WEATHER: dict[str, tuple[int, str]] = {
    "Seoul": (18, "부분적으로 흐림"),
    "Busan": (21, "맑음"),
    "Daegu": (24, "맑음"),
}
EXPECTED_ANSWER = "서울은 18도, 부분적으로 흐림입니다."
CITY_SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string", "description": "도시의 영어 이름. 예: Seoul"}},
    "required": ["city"],
    "additionalProperties": False,
}
NO_ARGS = {"type": "object", "properties": {}, "additionalProperties": False}


def get_weather(city: str) -> str:
    """도시의 날씨를 JSON 글자로. 대소문자는 가리지 않는다(글: 날씨 API가 소문자를 받아도 같은 결과)."""
    key = city.strip().capitalize()
    if key not in WEATHER:
        raise ValueError(f"모르는 도시: {city}")
    temp, sky = WEATHER[key]
    return json.dumps({"city": key, "temp_c": temp, "sky": sky}, ensure_ascii=False)


def get_location() -> str:
    """사용자가 있는 도시. 이 예제에서는 늘 서울이다."""
    return json.dumps({"city": "Seoul"})


def weather_tools() -> list[Tool]:
    """get_weather와 get_location."""
    return [
        Tool("get_weather", "도시의 현재 날씨를 돌려준다.", get_weather, CITY_SCHEMA),
        Tool("get_location", "사용자가 있는 도시를 돌려준다.", get_location, NO_ARGS),
    ]


# 한 턴의 대본: 모델 호출마다 부를 tool들, 그리고 마지막 답.
Calls = list[tuple[str, dict]]


@dataclass(frozen=True)
class Script:
    """가짜 모델이 한 턴에 할 일. steps를 차례로 부르고, 다 부르면 answer를 낸다."""

    steps: tuple[Calls, ...]
    answer: str


def weather_call(city: str = "Seoul") -> Calls:
    """get_weather 호출 하나."""
    return [("get_weather", {"city": city})]


CASES: dict[str, Script] = {
    "A 같은 호출, 말만 다름": Script(
        (weather_call(),), "지금 서울은 18도이고 부분적으로 흐립니다."
    ),
    "B 인자 소문자 seoul": Script((weather_call("seoul"),), EXPECTED_ANSWER),
    "C 앞에 get_location 한 번 더": Script(
        ([("get_location", {})], weather_call()), EXPECTED_ANSWER
    ),
    "D tool 없이 답만": Script((), EXPECTED_ANSWER),
    "E tool은 맞고 틀린 답": Script((weather_call(),), "부산은 18도, 맑음입니다."),
}
# 세 턴짜리: 부산 턴만 인자가 소문자다.
THREE_TURNS: tuple[tuple[str, Script], ...] = (
    ("서울 날씨 알려줘", Script((weather_call(),), EXPECTED_ANSWER)),
    ("부산은?", Script((weather_call("busan"),), "부산은 21도, 맑음입니다.")),
    ("대구는?", Script((weather_call("Daegu"),), "대구는 24도, 맑음입니다.")),
)


def scripted_llm(script: Script, counter: TokenTable) -> FakeLLM:
    """대본대로 응답하는 가짜 모델. 마지막 user 메시지 뒤의 assistant 수로 몇 번째 호출인지 안다."""

    def respond(messages: Sequence[Message]) -> tuple[str, Calls]:
        last_user = max(i for i, m in enumerate(messages) if m.role == "user")
        step = sum(1 for m in messages[last_user:] if m.role == "assistant")
        if step < len(script.steps):
            return "", script.steps[step]
        return script.answer, []

    return FakeLLM([Rule("script", lambda _m: True, respond)], counter)


def run_turns(
    turns: Sequence[tuple[str, Script]], run_id: str, counter: TokenTable | None = None
) -> tuple[list[RunResult], list[TraceEvent]]:
    """턴을 차례로 돌린다. 앞 턴의 메시지를 이어 받는다. 턴마다 run_id에 #t1, #t2를 붙인다."""
    counter = counter or TokenTable()
    messages: list[Message] = [system(SYSTEM)]
    runs: list[RunResult] = []
    events: list[TraceEvent] = []
    for i, (question, script) in enumerate(turns, 1):
        run = run_agent(scripted_llm(script, counter), weather_tools(), [*messages, user(question)])
        runs.append(run)
        events += trace_run(run, f"{run_id}#t{i}")
        messages = run.messages
    return runs, events


def case_traces(counter: TokenTable | None = None) -> dict[str, list[TraceEvent]]:
    """다섯 경우를 돌려 경우마다의 trace를 돌려준다. 질문은 모두 "서울 날씨 알려줘"다."""
    return {
        label: run_turns([("서울 날씨 알려줘", script)], label[0], counter)[1]
        for label, script in CASES.items()
    }


def per_turn(events: Sequence[TraceEvent]) -> tuple[list[list[ToolUse]], list[str]]:
    """trace에서 턴마다의 (tool 호출 목록, 답)을 꺼낸다. run_id 끝의 #t 번호로 턴을 가른다."""
    turns: dict[str, list[TraceEvent]] = {}
    for e in events:
        turns.setdefault(e.run_id, []).append(e)
    return [tool_uses(t) for t in turns.values()], [final_answer(t) for t in turns.values()]
