"""가장 작은 agent loop: 모델 호출 → tool 실행 → 결과를 목록에 붙임 → 멈출지 봄.

workflow는 코드가 순서를 정한다. agent는 모델이 정한다. 프로그램은 모델이 tool을 부르는 동안
그 tool을 돌려 결과를 붙이고 다시 묻는다. 멈추는 조건은 둘이다.
1. 모델이 tool 없이 글자만 낸다(답).
2. 모델 호출이 max_turns번에 닿는다(답을 못 냈다).
2번이 없으면 tool이 계속 실패할 때 loop가 끝나지 않는다.

실제: Anthropic 「Building effective agents」(2024-12-19)의 agent 정의와 같은 꼴이다.
https://www.anthropic.com/engineering/building-effective-agents
OpenAI Agents SDK의 Runner도 max_turns를 넘으면 MaxTurnsExceeded로 멈춘다.
https://openai.github.io/openai-agents-python/running_agents/
줄인 것: 병렬 tool 실행, streaming, 재시도는 없다. tool은 부른 순서대로 하나씩 돈다.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from mini_agent.llm import LLM
from mini_agent.messages import Message, ToolCall
from mini_agent.tools import Tool, execute

# 기본 최대 호출 수. 실제: OpenAI Agents SDK의 DEFAULT_MAX_TURNS도 10이다.
DEFAULT_MAX_TURNS = 10


@dataclass(frozen=True)
class LLMCall:
    """모델 호출 한 번의 기록.

    Attributes:
        turn: 몇 번째 호출인지(1부터).
        prompt_tokens: 입력 token 수.
        reply: 모델이 낸 메시지.
        completion_tokens: 생성 token 수. 모델이 알려 주지 않으면 0(step02에서 더했다).
    """

    turn: int
    prompt_tokens: int
    reply: Message
    completion_tokens: int = 0


@dataclass(frozen=True)
class ToolRun:
    """tool 실행 한 번의 기록."""

    turn: int
    call: ToolCall
    result: Message


@dataclass
class RunResult:
    """agent 실행 한 번의 결과.

    Attributes:
        answer: 모델의 답. max_turns에 닿아 멈췄으면 None.
        stopped: 답 없이 멈춘 까닭. 답을 냈으면 None.
        messages: 끝났을 때의 메시지 목록 전체.
        calls: 모델 호출 기록.
        tool_runs: tool 실행 기록.
    """

    answer: str | None
    stopped: str | None
    messages: list[Message]
    calls: list[LLMCall] = field(default_factory=list)
    tool_runs: list[ToolRun] = field(default_factory=list)

    @property
    def prompt_tokens(self) -> list[int]:
        """호출마다의 입력 token 수."""
        return [c.prompt_tokens for c in self.calls]

    @property
    def completion_tokens(self) -> list[int]:
        """호출마다의 생성 token 수."""
        return [c.completion_tokens for c in self.calls]

    @property
    def total_prompt_tokens(self) -> int:
        """모든 호출의 입력 token 합. agent 비용의 대부분이다."""
        return sum(self.prompt_tokens)

    def tools_called(self) -> list[str]:
        """실행한 tool 이름을 차례대로."""
        return [r.call.name for r in self.tool_runs]


def run_agent(
    llm: LLM,
    tools: Sequence[Tool],
    messages: Sequence[Message],
    max_turns: int = DEFAULT_MAX_TURNS,
) -> RunResult:
    """모델이 답할 때까지, 또는 호출이 max_turns번에 닿을 때까지 돈다.

    Args:
        llm: 부를 모델.
        tools: 모델이 부를 수 있는 tool.
        messages: 시작 목록(system, user). 복사해서 쓰므로 넘긴 목록은 바뀌지 않는다.
        max_turns: 모델 호출의 최대 횟수.
    """
    result = RunResult(answer=None, stopped=None, messages=list(messages))
    for turn in range(1, max_turns + 1):
        completion = llm.complete(result.messages, tools)
        reply = completion.message
        result.calls.append(
            LLMCall(turn, completion.prompt_tokens, reply, completion.completion_tokens)
        )
        result.messages.append(reply)
        if not reply.tool_calls:
            result.answer = reply.content
            return result
        for call in reply.tool_calls:
            tool_msg = execute(call, tools)
            result.tool_runs.append(ToolRun(turn, call, tool_msg))
            result.messages.append(tool_msg)
    result.stopped = f"max_turns={max_turns}"
    return result
