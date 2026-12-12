"""tool 실행 전의 권한 검사와 사람의 승인.

step02의 관문은 "인자가 맞는가"를 봤다. 인자가 맞아도 실행하면 안 되는 호출이 있다. 회의록 속에 숨은
문장 때문에 모르는 주소가 받는 사람에 들어간 메일처럼. 이 모듈은 관문 앞에 두 겹을 더한다.

1. 정책(Policy): tool마다 allow(바로 실행), ask(사람에게 묻기), deny(막기)를 정한다.
   guard는 인자를 보고 막는 규칙이다(받는 사람 도메인 허용 목록 같은). guard가 rule보다 먼저다.
2. 승인(interrupt와 resume): ask인 호출이 나오면 run은 실행하지 않고 interrupt로 끝난다.
   사람의 답은 같은 thread의 다음 run 입력의 resume 목록에 실려 온다. 답이 없는 interrupt를
   승인으로 짐작하지 않는다.

실제:
- AG-UI Interrupts(reason, toolCallId, resume 규칙): https://docs.ag-ui.com/concepts/interrupts
- AG-UI Interrupts and Resume: https://docs.ag-ui.com/spec/1.0/basic/patterns/interrupt-resume
- OpenAI Agents SDK의 tool guardrails: https://openai.github.io/openai-agents-python/guardrails/

줄인 것: 승인 화면, 만료(expiresAt), responseSchema 검사, 승인하며 인자 고치기(approve with edits)는 없다.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from mini_agent.messages import Message, ToolCall
from mini_agent.tools import error_result

ALLOW = "allow"
ASK = "ask"
DENY = "deny"
ACTIONS = (ALLOW, ASK, DENY)

# guard: 호출을 보고 막을 까닭을 돌려준다. 막지 않으면 None.
Guard = Callable[[ToolCall], str | None]


@dataclass(frozen=True)
class Verdict:
    """정책이 호출 하나에 내린 판정."""

    action: str
    reason: str = ""


@dataclass
class Policy:
    """tool 호출마다 allow, ask, deny를 정한다.

    Attributes:
        rules: tool 이름 → 판정. 표에 없는 tool은 default를 따른다.
        default: 표에 없는 tool의 판정. 모르는 tool은 묻는 쪽이 안전하므로 ask다.
        guards: 인자를 보고 막는 규칙. 하나라도 걸리면 rules보다 먼저 deny다.
    """

    rules: dict[str, str] = field(default_factory=dict)
    default: str = ASK
    guards: list[Guard] = field(default_factory=list)

    def __post_init__(self) -> None:
        for name, action in [*self.rules.items(), ("default", self.default)]:
            if action not in ACTIONS:
                raise ValueError(f"{name}: 판정은 {ACTIONS} 가운데 하나다. 받은 값 {action!r}")

    def check(self, call: ToolCall) -> Verdict:
        """호출 하나의 판정. guard가 먼저, 그다음 rules, 마지막이 default다."""
        for guard in self.guards:
            reason = guard(call)
            if reason:
                return Verdict(DENY, reason)
        action = self.rules.get(call.name, self.default)
        return Verdict(action, f"policy for {call.name}: {action}")


def allowed_domains(domains: Sequence[str], arg: str = "to") -> Guard:
    """받는 사람 주소가 모두 허용한 도메인인지 보는 guard를 만든다.

    Args:
        domains: 허용할 도메인(예: "corp.example").
        arg: 주소 목록이 들어 있는 인자 이름. 그 인자가 없는 호출은 지나간다.
    """

    def guard(call: ToolCall) -> str | None:
        addresses = call.arguments.get(arg)
        if not isinstance(addresses, list):
            return None
        outside = [a for a in addresses if str(a).rsplit("@", 1)[-1] not in domains]
        if outside:
            return f"recipient {', '.join(outside)} is outside allowed domains {', '.join(domains)}"
        return None

    return guard


def denied(call: ToolCall, reason: str) -> Message:
    """정책이 막은 호출의 tool 메시지. 실행하지 않았다는 것과 까닭을 모델에게 알린다."""
    return error_result(call, f"Error: denied by policy: {reason}")


@dataclass(frozen=True)
class Interrupt:
    """run이 사람의 답을 기다리며 끝난 까닭 하나. AG-UI의 interrupt와 같은 필드다.

    Attributes:
        id: interrupt의 id. resume이 이 값으로 답을 가리킨다.
        tool_call_id: 기다리는 tool 호출. reason이 tool_call이면 꼭 있어야 한다.
        message: 화면에 띄울 물음.
        reason: 기다리는 까닭의 종류. 여기서는 늘 tool_call이다.
    """

    id: str
    tool_call_id: str
    message: str
    reason: str = "tool_call"

    def to_json(self) -> dict[str, str]:
        """RUN_FINISHED outcome의 interrupts 한 줄. 글의 JSON과 같은 키 순서다."""
        return {
            "id": self.id,
            "reason": self.reason,
            "toolCallId": self.tool_call_id,
            "message": self.message,
        }


def interrupts_for(calls: Sequence[ToolCall]) -> list[Interrupt]:
    """ask인 호출마다 interrupt 하나. id는 호출 id에서 따온다(c-1 → i-1).

    호출 id가 thread 안에서 겹치지 않으므로 interrupt id도 run이 바뀌어도 겹치지 않는다.
    """
    return [
        Interrupt("i-" + call.id.removeprefix("c-"), call.id, f"{call.name}을 실행할까요?")
        for call in calls
    ]


class ResumeError(ValueError):
    """resume 입력이 규칙에 맞지 않을 때. 새 run을 시작하기 전에 막는다(AG-UI의 RunError 자리)."""


def check_resume(
    interrupts: Sequence[Interrupt], thread_id: str, run_input: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """다음 run의 입력이 앞 run의 interrupt를 빠짐없이 다뤘는지 본다.

    Returns:
        interrupt id → resume 한 줄.

    Raises:
        ResumeError: thread가 다르거나, 모르는 interrupt를 가리키거나, 빠진 interrupt가 있을 때.
            빠진 것을 승인으로 짐작하지 않는다.
    """
    if run_input.get("threadId") != thread_id:
        raise ResumeError(f"thread가 다르다: {run_input.get('threadId')!r} != {thread_id!r}")
    entries = {e["interruptId"]: e for e in run_input.get("resume", [])}
    known = {i.id for i in interrupts}
    unknown = sorted(set(entries) - known)
    missing = sorted(known - set(entries))
    if unknown:
        raise ResumeError(f"모르는 interrupt: {', '.join(unknown)}")
    if missing:
        raise ResumeError(f"답이 없는 interrupt: {', '.join(missing)}")
    return entries


def is_approved(entry: dict[str, Any]) -> bool:
    """승인인지. status가 resolved이고 payload.approved가 True일 때만 승인이다.

    거절은 status가 아니라 payload 안의 approved false로 온다. cancelled는 답을 하지 않은 것이므로
    승인이 아니다.
    """
    payload = entry.get("payload") or {}
    return entry.get("status") == "resolved" and payload.get("approved") is True


def rejected(call: ToolCall, entry: dict[str, Any]) -> Message:
    """사람이 거절하거나 취소한 호출의 tool 메시지."""
    how = "rejected" if entry.get("status") == "resolved" else "cancelled"
    return error_result(call, f"Error: user {how} {call.name} (interrupt {entry['interruptId']})")


def resume_input(thread_id: str, run_id: str, answers: dict[str, bool]) -> dict[str, Any]:
    """화면이 보내는 다음 run의 입력. answers는 interrupt id → 승인 여부다."""
    resume = [
        {"interruptId": iid, "status": "resolved", "payload": {"approved": ok}}
        for iid, ok in answers.items()
    ]
    return {"threadId": thread_id, "runId": run_id, "resume": resume}
