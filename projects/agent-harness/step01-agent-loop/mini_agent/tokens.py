"""모델에 들어가는 입력 token 수를 세는 쪽.

agent의 비용은 대부분 입력 token이다. 호출마다 메시지 목록 전체를 다시 보내므로,
목록이 길어질수록 같은 앞부분을 몇 번이고 다시 읽는다. 이 파일은 "메시지 목록 → token 수"를 정한다.

step01은 글 「Workflow와 Agent는 무엇이 다를까?」가 정한 가정 값을 쓴다. 메시지 종류마다
token 수를 하나씩 정해 두고 더한다. 진짜 tokenizer로 잰 값은 step02부터 쓴다.

실제: 서버는 응답의 usage.prompt_tokens로 이 수를 알려 준다.
줄인 것: chat template이 붙이는 역할 표시 token은 따로 세지 않고 가정 값 안에 넣었다.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from mini_agent.messages import Message


class TokenCounter(Protocol):
    """메시지 목록 하나를 모델에 넣을 때의 입력 token 수를 센다."""

    def count(self, messages: Sequence[Message]) -> int:
        """messages를 한 번에 넣을 때의 입력 token 수."""
        ...


@dataclass(frozen=True)
class AssumedCost:
    """메시지 종류마다 정해 둔 token 수를 더하는 counter.

    Attributes:
        system: system 글자 → token 수. 같은 system이라도 tool 설명을 붙이면 길어진다.
        user: user 메시지 하나.
        tool_call: tool을 부르는 assistant 메시지 하나.
        tool_result: tool 이름 → 성공한 결과 하나의 token 수.
        error_result: 실패한 결과 하나.
    """

    system: Mapping[str, int]
    user: int
    tool_call: int
    tool_result: Mapping[str, int] = field(default_factory=dict)
    error_result: int = 0

    def count(self, messages: Sequence[Message]) -> int:
        """메시지마다 가정 값을 찾아 더한다."""
        return sum(self._one(m) for m in messages)

    def _one(self, m: Message) -> int:
        if m.role == "system":
            return self.system[m.content]
        if m.role == "user":
            return self.user
        if m.role == "assistant":
            # 이 예제에서 목록에 남는 assistant 메시지는 tool 호출뿐이다.
            return self.tool_call
        if m.is_error:
            return self.error_result
        return self.tool_result[m.name or ""]
