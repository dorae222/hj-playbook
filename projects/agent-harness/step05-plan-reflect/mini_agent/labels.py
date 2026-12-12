"""글 「ReAct에서 도구가 예외를 던지면 그 예외는 어디로 갈까?」의 헤드라인 분류 예제.

헤드라인 「코스피 사흘째 하락 2,400선 위협」을 주제 라벨 일곱 개 중 하나로 분류한다. tool
label_glossary는 라벨 하나를 받아 뜻을 돌려주고, 일곱 라벨에 없는 값이면 ValueError를 던진다.

글은 DSPy 3.3.0의 ReAct로 이 예를 돌렸다. DSPy는 인자를 dict[str, Any]로만 받아서, 후보 밖 값
"코스피"와 틀린 키 {"name": "경제"}가 모두 함수까지 가서 예외가 되고 observation으로 돌아왔다.
여기서는 같은 모델 응답을 두 가지 tool로 받는다.
- loose: 인자를 검사하지 않는다(DSPy와 같은 자리). 예외가 함수 안에서 난다.
- strict: JSON Schema(enum, required, additionalProperties false)로 먼저 검사한다. 함수를 부르지 않는다.

DSPy와 다른 점 두 가지도 남긴다.
- 없는 tool 이름: DSPy는 AdapterParseError로 프로그램이 멈춘다. 여기서는 observation으로 돌려준다.
- 매번 깨지는 tool: DSPy는 max_iters 뒤 extract가 category='경제'를 채워 정상처럼 끝난다.
  여기서는 answer가 None이고 stopped에 이유가 남는다.

실제: https://github.com/stanfordnlp/dspy/blob/3.3.0/dspy/predict/react.py
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from mini_agent.llm import FakeLLM, Rule
from mini_agent.loop import RunResult, run_agent
from mini_agent.messages import Message, system, user
from mini_agent.tokens import TokenTable
from mini_agent.tools import Tool

LABELS = [
    "IT과학",
    "경제",
    "사회",
    "생활문화",
    "세계",
    "스포츠",
    "정치",
]  # KLUE-TC(YNAT)의 일곱 주제
GLOSSARY = {"경제": "기업, 금융, 증권, 부동산, 물가와 경기를 다룬다."}
HEADLINE = "코스피 사흘째 하락 2,400선 위협"
ANSWER = "경제"
LABEL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"label": {"type": "string", "enum": LABELS}},
    "required": ["label"],
    "additionalProperties": False,
}
LABEL_SYSTEM = (
    "헤드라인 하나를 주제 라벨 하나로 분류한다. 라벨은 " + ", ".join(LABELS) + " 가운데 하나다. "
    "라벨의 뜻이 헷갈리면 label_glossary로 확인한 뒤 라벨 이름만 답한다."
)
BROKEN_MAX_TURNS = 3  # 글의 max_iters=3

# 모델이 차례로 낼 호출. 첫 호출이 틀리고 둘째 호출에서 고친다.
SCRIPTS: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "bad_value": [("label_glossary", {"label": "코스피"}), ("label_glossary", {"label": "경제"})],
    "bad_key": [("label_glossary", {"name": "경제"}), ("label_glossary", {"label": "경제"})],
    "bad_name": [("label_lookup", {"label": "경제"}), ("label_glossary", {"label": "경제"})],
}


@dataclass
class Calls:
    """함수가 실제로 불린 기록. 검사가 함수 앞에서 막았는지 볼 때 쓴다."""

    args: list[dict[str, Any]] = field(default_factory=list)


def glossary_tool(strict: bool, calls: Calls) -> Tool:
    """label_glossary. strict면 LABEL_SCHEMA로 검사하고, 아니면 아무 object나 받는다."""

    def label_glossary(label: str) -> str:
        calls.args.append({"label": label})
        if label not in LABELS:
            raise ValueError(f"후보 라벨이 아니다: {label}")
        return GLOSSARY.get(label, "(정의 생략)")

    return Tool(
        "label_glossary",
        "주제 라벨 하나의 뜻을 돌려준다.",
        label_glossary,
        LABEL_SCHEMA if strict else None,
    )


def broken_tool_def(calls: Calls) -> Tool:
    """무조건 RuntimeError를 던지는 tool. 예외가 어디까지 가는지 볼 때 쓴다."""

    def broken_tool(headline: str) -> str:
        calls.args.append({"headline": headline})
        raise RuntimeError("도구 안에서 일부러 던진 예외")

    return Tool("broken_tool", "헤드라인을 분석한다.", broken_tool)


def scripted_rules(steps: Sequence[tuple[str, dict[str, Any]]]) -> list[Rule]:
    """i번째 호출에서 steps[i]를 부르고, steps를 다 쓰면 ANSWER로 답하는 응답 표."""

    def n_replies(messages: Sequence[Message]) -> int:
        return sum(1 for m in messages if m.role == "assistant")

    rules = [
        Rule(f"step{i}", lambda ms, i=i: n_replies(ms) == i, lambda ms, s=s: ("", [s]))
        for i, s in enumerate(steps)
    ]
    return [*rules, Rule("answer", lambda ms: True, lambda ms: (ANSWER, []))]


def start_messages() -> list[Message]:
    """분류 문제의 시작 목록."""
    return [system(LABEL_SYSTEM), user(HEADLINE)]


def run_label(script: str, strict: bool) -> tuple[RunResult, Calls]:
    """SCRIPTS의 한 줄을 돌린다. 결과와 함수가 실제로 불린 기록을 돌려준다."""
    calls = Calls()
    llm = FakeLLM(scripted_rules(SCRIPTS[script]), TokenTable())
    return run_agent(llm, [glossary_tool(strict, calls)], start_messages()), calls


def run_broken(max_turns: int = BROKEN_MAX_TURNS) -> tuple[RunResult, Calls]:
    """모델이 매번 broken_tool을 부른다. max_turns를 다 쓰고 멈춘다."""
    calls = Calls()
    steps = [("broken_tool", {"headline": HEADLINE})] * max_turns
    llm = FakeLLM(scripted_rules(steps), TokenTable())
    return run_agent(llm, [broken_tool_def(calls)], start_messages(), max_turns), calls


def error_count(result: RunResult) -> int:
    """trace에서 실패한 tool 결과의 수. 반환값만 보지 말고 이 수를 같이 본다."""
    return sum(1 for r in result.tool_runs if r.result.is_error)
