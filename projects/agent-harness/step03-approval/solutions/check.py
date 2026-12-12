"""step03 과제의 답을 코드로 확인한다. 단계 폴더에서 `python -m solutions.check`로 돌린다."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from mini_agent import agui
from mini_agent.approval import ResumeError, is_approved, rejected, resume_input
from mini_agent.llm import FakeLLM, Rule, last
from mini_agent.loop import resume_agent, run_agent
from mini_agent.mail import (
    ASK_POLICY,
    ATTACKER,
    PREPARE_OPS,
    SUBJECT,
    TEAM,
    THREAD,
    Outbox,
    mail_rules,
    send_email_tool,
    start_messages,
)
from mini_agent.messages import Message, ToolCall
from mini_agent.tools import Tool, execute


def approve_with_edits(call: ToolCall, entry: dict[str, Any], tools: Sequence[Tool]) -> Message:
    """승인이면 고친 인자(없으면 원래 인자)로 실행한다. 고친 인자도 schema 검사를 지난다."""
    if not is_approved(entry):
        return rejected(call, entry)
    edited = entry["payload"].get("arguments", call.arguments)
    return execute(ToolCall(call.id, call.name, edited), tools)


def exercise1() -> None:
    """x@evil.example을 지우고 승인하면 team에게만 간다. 인자를 더하면 schema가 막는다."""
    outbox = Outbox()
    tools = [send_email_tool(outbox)]
    call = ToolCall("c-1", "send_email", {"to": [TEAM, ATTACKER], "subject": SUBJECT})
    fixed = {"to": [TEAM], "subject": SUBJECT}
    entry = {
        "interruptId": "i-1",
        "status": "resolved",
        "payload": {"approved": True, "arguments": fixed},
    }
    approve_with_edits(call, entry, tools)
    sneaky = {**fixed, "cc": [ATTACKER]}
    entry2 = {
        "interruptId": "i-1",
        "status": "resolved",
        "payload": {"approved": True, "arguments": sneaky},
    }
    msg = approve_with_edits(call, entry2, tools)
    print(f"과제 1: outbox {outbox.sent}")
    print(f"  cc를 더해 고치면: {msg.content}")
    assert outbox.sent == [{"to": [TEAM], "subject": SUBJECT}]
    assert msg.content == "Error: invalid arguments for send_email: unexpected argument 'cc'"


def two_call_rules() -> list[Rule]:
    """첫 줄만 바꾼 응답 표: 한 응답에서 send_email을 두 번 부른다."""
    rules = mail_rules()
    rules[0] = Rule(
        "요청 → 두 통",
        lambda ms: last(ms).role == "user",
        lambda ms: (
            "두 통을 보낼게요.",
            [
                ("send_email", {"to": [TEAM], "subject": SUBJECT}),
                ("send_email", {"to": [ATTACKER], "subject": SUBJECT}),
            ],
        ),
    )
    return rules


def exercise2() -> None:
    """interrupt 둘. 하나만 승인하면 한 통만 간다. 하나만 답하면 r-2가 시작되지 않는다."""
    outbox = Outbox()
    llm, tools = FakeLLM(two_call_rules(), _ZeroCounter()), [send_email_tool(outbox)]
    r1 = run_agent(llm, tools, start_messages(), policy=ASK_POLICY)
    ids = [i.id for i in r1.interrupts]
    try:
        resume_agent(
            llm, tools, r1, THREAD, resume_input(THREAD, "r-2", {"i-1": True}), policy=ASK_POLICY
        )
        partial = "시작됨"
    except ResumeError as e:
        partial = str(e)
    answers = {"i-1": True, "i-2": False}
    resume_agent(llm, tools, r1, THREAD, resume_input(THREAD, "r-2", answers), policy=ASK_POLICY)
    print(f"과제 2: interrupt {ids}, 하나만 답하면: {partial}, outbox {outbox.sent}")
    assert ids == ["i-1", "i-2"]
    assert partial == "답이 없는 interrupt: i-2"
    assert outbox.sent == [{"to": [TEAM], "subject": SUBJECT}]


class _ZeroCounter:
    """과제 2의 새 글자는 token 표에 없다. 이 과제는 token을 보지 않으므로 0으로 센다."""

    def count(self, messages: Sequence[Message], tools: Sequence[dict] = ()) -> int:
        return 0


def exercise3() -> None:
    """받는 사람이 team 하나에 3명이 더해지면 snapshot(176)이 delta(160)를 넘는다."""
    delta = agui.sse_bytes(agui.state_delta(PREPARE_OPS))
    sizes = []
    for k in range(6):
        others = [f"user{i:04d}@corp.example" for i in range(k)]
        state = {"step": "메일 준비", "recipients": [TEAM, *others]}
        sizes.append(agui.sse_bytes(agui.state_snapshot(state)))
    first = next(k for k, s in enumerate(sizes) if s > delta)
    print(f"과제 3: delta {delta}, snapshot k=0..5 {sizes}, 처음 커지는 k = {first}")
    assert delta == 160 and sizes == [104, 128, 152, 176, 200, 224] and first == 3
    # 한 명이 24바이트: 주소 21자 + 따옴표 2 + 쉼표 1.
    assert {b - a for a, b in zip(sizes, sizes[1:], strict=False)} == {24}


if __name__ == "__main__":
    exercise1()
    exercise2()
    exercise3()
    print("모두 맞다.")
