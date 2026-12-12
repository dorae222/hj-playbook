"""글 「Tool Calling은 모델 안에서 어떤 글자로 오갈까?」의 날씨 예제.

질문 하나("서울과 도쿄의 기온 차이는?"), tool 하나(get_weather), 서울 22도와 도쿄 18도.
글은 이 질문을 Qwen3-0.6B에 넣어 한 바퀴를 끝까지 따라갔다. 여기서는 모델 자리에 그 글에 적힌
생성 글자를 그대로 돌려주는 함수를 두고, template과 parser는 Python으로 다시 쓴 것을 쓴다.

글의 숫자(Qwen3 tokenizer): 질문만 11, tools 없이 렌더 23, tools를 넣고 렌더 204, tools가 더한 것 181,
첫 생성 42 token. 글의 같은 표에는 gpt-oss-20b 값(11, 78, 151, 73)도 있다. 이 단계는 Qwen3 template만
다시 쓰므로 gpt-oss 값은 재현하지 않는다.

실제: Hugging Face Qwen/Qwen3-0.6B(커밋 c1899de)로 greedy 생성. 글의 실행 환경은 transformers 5.9.0.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from mini_agent.hermes import parse_hermes, render_completion, render_qwen3
from mini_agent.llm import tool_results
from mini_agent.loop import RunResult, run_agent
from mini_agent.messages import Message, ToolCall, user
from mini_agent.served import Parser, ServedLLM
from mini_agent.tokens import TokenTable
from mini_agent.tools import Tool

QUESTION = "서울과 도쿄의 기온 차이는?"
CITY_TEMPS = {"Seoul": 22, "Tokyo": 18}  # 섭씨. 글의 tool 결과.
WEATHER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "city": {"type": "string", "enum": ["Seoul", "Tokyo"]},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
    },
    "required": ["city"],
    "additionalProperties": False,
}
# Qwen3-0.6B가 둘째 호출에서 생성한 답(글의 02_generate_qwen 출력, 멈춤 token 앞까지).
ANSWER = "서울의 현재 기온은 22°C이며, 도쿄의 현재 기온은 18°C입니다. 따라서 서울과 도쿄의 기온 차이는 22°C - 18°C = 4°C입니다."
# gpt-oss-20b가 harmony 형식으로 쓴 첫 생성(글이 harmony 문서의 예와 같은 꼴로 적은 210자).
HARMONY_COMPLETION = (
    "<|channel|>analysis<|message|>Need temperatures for Seoul and Tokyo. Call get_weather.<|end|>"
    "<|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json"
    '<|message|>{"city":"Seoul"}<|call|>'
)


def get_weather(city: str, unit: str = "celsius") -> str:
    """도시의 현재 기온을 JSON 글자로 돌려준다. 값은 글의 예제에 고정했다."""
    temp = CITY_TEMPS[city]
    if unit == "fahrenheit":
        temp = round(temp * 9 / 5 + 32)
    return json.dumps({"city": city, "temp": temp, "unit": unit})


def weather_tool() -> Tool:
    """글과 같은 이름·설명·schema의 get_weather."""
    return Tool("get_weather", "도시의 현재 기온을 돌려준다.", get_weather, WEATHER_SCHEMA)


def first_calls() -> list[ToolCall]:
    """Qwen3-0.6B가 첫 생성에서 한 번에 쓴 호출 두 개."""
    return [
        ToolCall("", "get_weather", {"city": "Seoul"}),
        ToolCall("", "get_weather", {"city": "Tokyo"}),
    ]


def qwen3_generate(messages: Sequence[Message]) -> str:
    """글에 적힌 Qwen3-0.6B의 생성 글자를 돌려주는 가짜 모델. 결과가 오기 전에는 호출, 뒤에는 답."""
    if not tool_results(messages):
        return render_completion("", first_calls())
    return ANSWER


def harmony_generate(messages: Sequence[Message]) -> str:
    """gpt-oss 꼴로 생성하는 가짜 모델. hermes parser와 짝이 맞지 않는 예를 만들 때 쓴다."""
    return HARMONY_COMPLETION


def run_weather(
    parser: Parser = parse_hermes, harmony: bool = False, max_turns: int = 5
) -> RunResult:
    """날씨 질문 하나를 ServedLLM으로 돌린다. harmony=True면 모델이 gpt-oss 꼴 글자를 낸다."""
    llm = ServedLLM(harmony_generate if harmony else qwen3_generate, parser)
    return run_agent(llm, [weather_tool()], [user(QUESTION)], max_turns)


def prompt_tokens_table(counter: TokenTable | None = None) -> dict[str, int]:
    """글의 token 표(Qwen3 열)를 다시 센다: 질문만, tools 없이, tools를 넣고, tools가 더한 것."""
    counter = counter or TokenTable()
    messages = [user(QUESTION)]
    bare = counter.count_text(render_qwen3(messages))
    with_tools = counter.count_text(render_qwen3(messages, [weather_tool().to_openai()]))
    return {
        "question": counter.count_text(QUESTION),
        "no_tools": bare,
        "with_tools": with_tools,
        "added_by_tools": with_tools - bare,
    }
