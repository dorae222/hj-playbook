"""tool 하나와, 모델이 부른 tool을 실행해 결과 메시지로 바꾸는 함수.

tool은 프로그램이 실행한다. 모델은 이름과 인자를 적을 뿐이다. 프로그램은 그 이름의 함수를 찾아
부르고, 돌려받은 글자를 tool 메시지로 목록 끝에 붙인다. 함수가 예외를 던지면 프로그램을 멈추지
않고 예외를 글자로 바꿔 모델에게 보여 준다. 다음 판단은 모델이 한다.

실제: OpenAI Agents SDK의 function tool, LangGraph의 ToolNode가 같은 일을 한다.
https://openai.github.io/openai-agents-python/tools/
https://langchain-ai.github.io/langgraph/reference/agents/
줄인 것: 인자 검사(JSON Schema)는 step02에서 더한다. 여기서는 이름만 확인한다.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from mini_agent.messages import Message, ToolCall


@dataclass(frozen=True)
class Tool:
    """모델에게 보여 주는 이름·설명과, 실제로 돌릴 함수.

    Attributes:
        name: 모델이 부를 이름.
        description: 모델이 언제 이 tool을 부를지 고를 때 읽는 설명.
        func: 인자를 키워드로 받아 결과 글자를 돌려주는 함수.
    """

    name: str
    description: str
    func: Callable[..., str]


def execute(call: ToolCall, tools: Sequence[Tool]) -> Message:
    """모델이 부른 tool 하나를 돌려 tool 메시지를 만든다.

    없는 이름이거나 함수가 예외를 던지면 is_error=True인 메시지를 돌려준다. 예외를 다시 던지지 않는다.
    """
    by_name = {t.name: t for t in tools}
    if call.name not in by_name:
        return _error(call, f"Error: unknown tool {call.name!r}")
    try:
        result = by_name[call.name].func(**call.arguments)
    except Exception as exc:
        # 어떤 예외든 모델에게 보여 준다. 프로그램을 멈추면 모델이 다른 길을 고를 기회가 없다.
        return _error(call, f"Error: {type(exc).__name__}: {exc}")
    return Message("tool", result, tool_call_id=call.id, name=call.name)


def _error(call: ToolCall, text: str) -> Message:
    """실패를 알리는 tool 메시지."""
    return Message("tool", text, tool_call_id=call.id, name=call.name, is_error=True)
