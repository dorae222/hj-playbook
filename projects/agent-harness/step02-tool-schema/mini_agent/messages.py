"""모델과 프로그램이 주고받는 메시지 한 줄과 tool 호출 하나.

모델은 상태를 갖지 않는다. 대화는 프로그램이 들고 있는 메시지 목록이고,
호출할 때마다 그 목록 전체를 모델에 다시 보낸다. 이 파일은 그 목록의 원소를 정한다.

실제: OpenAI Chat Completions의 message 형식과 같은 이름을 쓴다(role, content, tool_calls,
tool_call_id). https://platform.openai.com/docs/api-reference/chat/create
줄인 것: 이미지·음성 같은 content 조각, 메시지 이름(name)의 여러 쓰임, refusal 필드는 없다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True)
class ToolCall:
    """모델이 부르겠다고 한 tool 하나.

    Attributes:
        id: 이 호출의 이름표. tool 결과 메시지가 이 값으로 자기 호출을 가리킨다.
        name: 부를 tool 이름.
        arguments: tool에 넘길 인자. 모델은 JSON 글자로 내지만 여기서는 읽어 둔 dict로 둔다.

    Example:
        >>> ToolCall("c-1", "get_order", {"order_id": 1042}).short()
        'get_order(1042)'
    """

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def short(self) -> str:
        """기록에 찍을 짧은 꼴. 인자 값만 쉼표로 잇는다."""
        return f"{self.name}({', '.join(str(v) for v in self.arguments.values())})"


@dataclass(frozen=True)
class Message:
    """메시지 목록의 한 줄.

    Attributes:
        role: system(지시), user(사람), assistant(모델), tool(tool 결과) 가운데 하나.
        content: 글자. assistant가 tool만 부를 때는 빈 글자다.
        tool_calls: assistant가 부르겠다고 한 tool들. 없으면 이 메시지가 답이다.
        tool_call_id: tool 메시지가 어느 호출의 결과인지.
        name: tool 메시지를 만든 tool 이름.
        is_error: tool 결과가 실패였는지. 실제 API에는 없는 필드이고 token 셈과 기록에 쓴다.
    """

    role: Role
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None
    is_error: bool = False

    def to_openai(self) -> dict[str, Any]:
        """OpenAI 호환 서버에 보낼 dict. arguments는 JSON 글자로 바꾼다(API가 그렇게 받는다)."""
        out: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            out["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {
                        "name": c.name,
                        "arguments": json.dumps(c.arguments, ensure_ascii=False),
                    },
                }
                for c in self.tool_calls
            ]
        if self.tool_call_id is not None:
            out["tool_call_id"] = self.tool_call_id
        return out


def system(text: str) -> Message:
    """system 메시지 하나."""
    return Message("system", text)


def user(text: str) -> Message:
    """user 메시지 하나."""
    return Message("user", text)
