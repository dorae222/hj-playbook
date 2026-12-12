"""tool 하나와, 모델이 부른 tool을 검사하고 실행해 결과 메시지로 바꾸는 함수.

tool은 프로그램이 실행한다. 모델은 이름과 인자를 적을 뿐이다. step02는 실행 앞에 문을 두 개 둔다.
1. 이름: 등록된 tool인지 본다. 없으면 있는 이름 목록을 알려 준다.
2. 인자: tool의 parameters(JSON Schema)로 검사한다. 틀리면 함수를 부르지 않는다.
두 문을 지난 뒤 함수가 던진 예외는 step01처럼 글자로 바꿔 모델에게 보여 준다.

실제:
- OpenAI의 function tool 정의 꼴(type, function.name, description, parameters).
  https://platform.openai.com/docs/guides/function-calling
- DSPy 3.3.0 ReAct는 함수의 예외를 "Execution error in <tool>: ..." observation으로 바꾼다.
  인자는 dict[str, Any]로만 받아 키를 검사하지 않는다.
  https://github.com/stanfordnlp/dspy/blob/3.3.0/dspy/predict/react.py
줄인 것: DSPy는 traceback을 다섯 frame까지 붙인다. 여기서는 예외 종류와 메시지 한 줄만 둔다.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from mini_agent.messages import Message, ToolCall
from mini_agent.schema import validate

# 인자를 검사하지 않는 schema. DSPy ReAct의 next_tool_args가 받는 꼴과 같다.
ANY_OBJECT: dict[str, Any] = {"type": "object", "additionalProperties": True}


@dataclass(frozen=True)
class Tool:
    """모델에게 보여 주는 이름·설명·인자 schema와, 실제로 돌릴 함수.

    Attributes:
        name: 모델이 부를 이름.
        description: 모델이 언제 이 tool을 부를지 고를 때 읽는 설명.
        func: 인자를 키워드로 받아 결과 글자를 돌려주는 함수.
        parameters: 인자의 JSON Schema. 기본값은 아무 object나 받는다.
    """

    name: str
    description: str
    func: Callable[..., str]
    parameters: dict[str, Any] | None = None

    def schema(self) -> dict[str, Any]:
        """검사에 쓸 schema. parameters가 없으면 ANY_OBJECT."""
        return self.parameters if self.parameters is not None else ANY_OBJECT

    def to_openai(self) -> dict[str, Any]:
        """API의 tools 인자에 넣는 dict. 키 순서는 chat template이 JSON으로 옮길 때 그대로 남는다."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.schema(),
            },
        }


def execute(call: ToolCall, tools: Sequence[Tool]) -> Message:
    """모델이 부른 tool 하나를 검사하고 돌려 tool 메시지를 만든다.

    이름이 없거나, 인자가 schema에 맞지 않거나, 함수가 예외를 던지면 is_error=True인 메시지를
    돌려준다. 어느 경우에도 예외를 다시 던지지 않는다. 다음 판단은 모델이 한다.

    Example:
        >>> execute(ToolCall("c-1", "nope", {}), []).content
        "Error: unknown tool 'nope'. Available tools: (none)"
    """
    by_name = {t.name: t for t in tools}
    tool = by_name.get(call.name)
    if tool is None:
        names = ", ".join(by_name) or "(none)"
        return error_result(call, f"Error: unknown tool {call.name!r}. Available tools: {names}")
    problems = validate(tool.schema(), call.arguments)
    if problems:
        # 함수를 부르지 않는다. 무엇이 틀렸는지를 한 줄로 알려 주면 모델이 인자만 고쳐 다시 부를 수 있다.
        return error_result(
            call, f"Error: invalid arguments for {call.name}: {'; '.join(problems)}"
        )
    try:
        result = tool.func(**call.arguments)
    except Exception as exc:
        # 어떤 예외든 모델에게 보여 준다. DSPy ReAct와 같은 문구를 쓴다.
        return error_result(call, f"Execution error in {call.name}: {type(exc).__name__}: {exc}")
    return Message("tool", result, tool_call_id=call.id, name=call.name)


def error_result(call: ToolCall, text: str) -> Message:
    """실패를 알리는 tool 메시지."""
    return Message("tool", text, tool_call_id=call.id, name=call.name, is_error=True)
