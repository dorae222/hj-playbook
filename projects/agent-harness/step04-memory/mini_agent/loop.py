"""가장 작은 agent loop: 모델 호출 → tool 실행 → 결과를 목록에 붙임 → 멈출지 봄.

workflow는 코드가 순서를 정한다. agent는 모델이 정한다. 프로그램은 모델이 tool을 부르는 동안
그 tool을 돌려 결과를 붙이고 다시 묻는다. 멈추는 조건은 둘이다.
1. 모델이 tool 없이 글자만 낸다(답).
2. 모델 호출이 max_turns번에 닿는다(답을 못 냈다).
2번이 없으면 tool이 계속 실패할 때 loop가 끝나지 않는다.
step03에서 셋째 조건을 더했다.
3. 정책이 ask인 tool 호출이 나온다(interrupt). 사람의 답을 받아 resume_agent로 새 run을 돈다.

실제: Anthropic 「Building effective agents」(2024-12-19)의 agent 정의와 같은 꼴이다.
https://www.anthropic.com/engineering/building-effective-agents
OpenAI Agents SDK의 Runner도 max_turns를 넘으면 MaxTurnsExceeded로 멈춘다.
https://openai.github.io/openai-agents-python/running_agents/
줄인 것: 병렬 tool 실행, streaming, 재시도는 없다. tool은 부른 순서대로 하나씩 돈다.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from mini_agent.approval import (
    ASK,
    DENY,
    Interrupt,
    Policy,
    check_resume,
    denied,
    interrupts_for,
    is_approved,
    rejected,
)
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
        tool_runs: tool 실행 기록. 정책이 막거나 사람이 거절한 호출도 오류 메시지와 함께 남는다.
        interrupts: 사람의 답을 기다리며 멈췄을 때의 interrupt들(step03에서 더했다).
            이때 stopped는 "interrupt"다.
    """

    answer: str | None
    stopped: str | None
    messages: list[Message]
    calls: list[LLMCall] = field(default_factory=list)
    tool_runs: list[ToolRun] = field(default_factory=list)
    interrupts: list[Interrupt] = field(default_factory=list)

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
    policy: Policy | None = None,
) -> RunResult:
    """모델이 답할 때까지, 또는 호출이 max_turns번에 닿을 때까지 돈다.

    Args:
        llm: 부를 모델.
        tools: 모델이 부를 수 있는 tool.
        messages: 시작 목록(system, user). 복사해서 쓰므로 넘긴 목록은 바뀌지 않는다.
        max_turns: 모델 호출의 최대 횟수.
        policy: tool 호출마다 allow, ask, deny를 정하는 정책(step03). None이면 모두 allow다.
            ask인 호출이 하나라도 나오면 그 차례의 호출을 하나도 실행하지 않고 interrupt로 멈춘다.
    """
    result = RunResult(answer=None, stopped=None, messages=list(messages))
    return _drive(result, llm, tools, max_turns, policy)


def resume_agent(
    llm: LLM,
    tools: Sequence[Tool],
    interrupted: RunResult,
    thread_id: str,
    run_input: dict[str, Any],
    max_turns: int = DEFAULT_MAX_TURNS,
    policy: Policy | None = None,
) -> RunResult:
    """interrupt로 멈춘 run을 사람의 답으로 이어 새 run을 돈다.

    먼저 resume이 interrupt를 빠짐없이 다뤘는지 본다(빠지면 ResumeError, 모델을 부르지 않는다).
    그다음 멈춘 차례의 호출을 처리한다. 승인한 것은 실행하고, 거절하거나 취소한 것은 오류 메시지를
    붙이고, interrupt가 없던 호출은 정책대로 한다. 그 뒤는 run_agent와 같다.
    새 run이므로 호출 번호는 1부터 다시 센다. 앞 차례 호출의 처리는 turn 0으로 남긴다.
    """
    entries = check_resume(interrupted.interrupts, thread_id, run_input)
    by_call = {i.tool_call_id: entries[i.id] for i in interrupted.interrupts}
    result = RunResult(answer=None, stopped=None, messages=list(interrupted.messages))
    for call in result.messages[-1].tool_calls:
        entry = by_call.get(call.id)
        if entry is None:
            msg = _run_tool(call, tools, policy)
        else:
            msg = execute(call, tools) if is_approved(entry) else rejected(call, entry)
        result.tool_runs.append(ToolRun(0, call, msg))
        result.messages.append(msg)
    return _drive(result, llm, tools, max_turns, policy)


def _drive(
    result: RunResult, llm: LLM, tools: Sequence[Tool], max_turns: int, policy: Policy | None
) -> RunResult:
    """loop 본체. result의 목록을 이어 모델을 부르고 tool을 돌린다."""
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
        asks = [c for c in reply.tool_calls if policy and policy.check(c).action == ASK]
        if asks:
            # 실행하지 않고 멈춘다. 사람의 답은 다음 run의 입력으로 온다.
            result.interrupts = interrupts_for(asks)
            result.stopped = "interrupt"
            return result
        for call in reply.tool_calls:
            tool_msg = _run_tool(call, tools, policy)
            result.tool_runs.append(ToolRun(turn, call, tool_msg))
            result.messages.append(tool_msg)
    result.stopped = f"max_turns={max_turns}"
    return result


def _run_tool(call: ToolCall, tools: Sequence[Tool], policy: Policy | None) -> Message:
    """정책이 막지 않으면 실행한다. 막으면 실행하지 않고 까닭을 담은 오류 메시지를 낸다."""
    if policy is not None:
        verdict = policy.check(call)
        if verdict.action == DENY:
            return denied(call, verdict.reason)
    return execute(call, tools)
