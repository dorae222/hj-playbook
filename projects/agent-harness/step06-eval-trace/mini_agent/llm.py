"""모델 자리. 기본은 정해진 응답 표로 답하는 가짜 LLM이다.

agent loop가 모델에게 바라는 것은 하나다. 메시지 목록과 tool 목록을 받아 assistant 메시지 하나를
돌려주는 것. 그 메시지에 tool_calls가 있으면 tool을 부르겠다는 뜻이고, 없으면 답이다.

FakeLLM은 규칙(Rule)을 위에서부터 보고, 메시지 목록에 맞는 첫 규칙의 응답을 낸다.
난수가 없으므로 같은 목록에는 늘 같은 응답이 나온다. 그래서 테스트와 글의 숫자가 늘 같다.
입력 token 수는 counter로 센다. 실제 서버가 usage.prompt_tokens로 알려 주는 값의 자리다.

step02는 서버 안쪽을 한 겹 더 보여 주는 ServedLLM을 served.py에 둔다. 그쪽 모델은 메시지가 아니라
생성 글자를 내고, parser가 그 글자를 메시지로 바꾼다.

실제: OpenAI 호환 서버(vLLM 등)의 /v1/chat/completions. step06에서 그 서버를 부르는 쪽을 더한다.
줄인 것: 생성 중 멈춤(stop), 여러 후보(n)는 없다. FakeLLM은 출력 token 수를 세지 않는다.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from mini_agent.messages import Message, ToolCall
from mini_agent.tokens import TokenCounter
from mini_agent.tools import Tool


@dataclass(frozen=True)
class Completion:
    """모델 호출 한 번의 결과.

    Attributes:
        message: 모델이 낸 assistant 메시지.
        prompt_tokens: 이번 호출의 입력 token 수.
        completion_tokens: 이번 호출이 생성한 token 수. 모르면 0.
    """

    message: Message
    prompt_tokens: int
    completion_tokens: int = 0


class LLM(Protocol):
    """agent loop가 부르는 모델."""

    def complete(self, messages: Sequence[Message], tools: Sequence[Tool]) -> Completion:
        """메시지 목록과 tool 목록을 받아 assistant 메시지 하나를 낸다."""
        ...


# 규칙의 응답: 메시지 목록을 받아 (답 글자, 부를 tool들) 을 돌려준다. tool이 없으면 답이다.
Respond = Callable[[Sequence[Message]], tuple[str, list[tuple[str, dict]]]]


@dataclass(frozen=True)
class Rule:
    """응답 표의 한 줄.

    Attributes:
        name: 기록에 찍을 이름.
        when: 이 규칙을 쓸지 정하는 함수. 메시지 목록을 받는다.
        respond: 응답을 만드는 함수.
    """

    name: str
    when: Callable[[Sequence[Message]], bool]
    respond: Respond


class NoRuleMatched(LookupError):
    """응답 표에 맞는 줄이 없을 때."""


@dataclass
class FakeLLM:
    """응답 표로 답하는 결정적인 가짜 모델.

    Attributes:
        rules: 위에서부터 보는 응답 표.
        counter: 입력 token 수를 세는 counter.
        fired: 호출마다 쓴 규칙 이름. 무엇이 어떤 응답을 냈는지 따라갈 때 본다.
    """

    rules: list[Rule]
    counter: TokenCounter
    fired: list[str] = field(default_factory=list)
    _next_id: int = 0

    def complete(self, messages: Sequence[Message], tools: Sequence[Tool]) -> Completion:
        """맞는 첫 규칙의 응답을 assistant 메시지로 낸다."""
        rule = next((r for r in self.rules if r.when(messages)), None)
        if rule is None:
            raise NoRuleMatched(f"응답 표에 맞는 줄이 없다. 마지막 메시지: {messages[-1]}")
        self.fired.append(rule.name)
        text, calls = rule.respond(messages)
        tool_calls = tuple(self._call(name, args) for name, args in calls)
        reply = Message("assistant", text, tool_calls=tool_calls)
        # tool 정의도 prompt에 들어가므로 입력 token에 넣는다.
        return Completion(reply, self.counter.count(messages, [t.to_openai() for t in tools]))

    def _call(self, name: str, args: dict) -> ToolCall:
        # id는 c-1, c-2처럼 차례로 붙인다. 실제 서버는 무작위 글자를 쓴다.
        self._next_id += 1
        return ToolCall(f"c-{self._next_id}", name, dict(args))


def last(messages: Sequence[Message]) -> Message:
    """목록의 마지막 메시지. 규칙의 when에서 자주 쓴다."""
    return messages[-1]


def tool_results(messages: Sequence[Message], name: str | None = None) -> list[Message]:
    """목록에 있는 tool 메시지들. name을 주면 그 tool의 결과만."""
    return [m for m in messages if m.role == "tool" and (name is None or m.name == name)]
