"""`python -m mini_agent <예제>`로 step03의 예제를 돌려 기록을 찍는다.

예:
    python -m mini_agent events                        # run r-1의 AG-UI 이벤트 14개와 화면에 생기는 일
    python -m mini_agent mail --policy none            # 정책 없음: 숨은 주소까지 메일이 간다
    python -m mini_agent mail --policy ask --answer no # r-1은 interrupt, r-2에서 거절
    python -m mini_agent mail --policy ask --answer missing  # 답이 빠진 resume은 run 전에 막힌다
    python -m mini_agent mail --policy guarded --answer yes  # 도메인 guard가 먼저 막고, 고친 호출을 묻는다
    python -m mini_agent sizes                         # 받는 사람 수에 따른 snapshot과 delta 바이트

step02까지의 예제(weather, labels, broken)는 step02 폴더에서 돌린다. 코드는 이 폴더에도 그대로 있다.
"""

from __future__ import annotations

import argparse

from mini_agent import agui
from mini_agent.approval import ResumeError, resume_input
from mini_agent.labels import error_count
from mini_agent.loop import RunResult
from mini_agent.mail import (
    ASK_POLICY,
    GUARDED_POLICY,
    THREAD,
    recipient_sizes,
    resume_mail,
    run_events,
    run_mail,
)

POLICIES = {"none": None, "ask": ASK_POLICY, "guarded": GUARDED_POLICY}
# 받는 사람 수. 글의 표와 같다.
SIZES_N = (1, 10, 100, 1000)


def print_run(label: str, run: RunResult) -> None:
    """실행 한 번을 호출마다의 token 수, tool 결과, 끝난 모양과 함께 찍는다."""
    print(
        f"[{label}] LLM 호출 {len(run.calls)}번, tool 처리 {len(run.tool_runs)}번, 실패 {error_count(run)}번"
    )
    for r in (r for r in run.tool_runs if r.turn == 0):
        print(f"  (앞 run의 호출) tool {r.call.name}({r.call.arguments}) -> {r.result.content}")
    for call in run.calls:
        print(f"  LLM {call.turn}번째 호출  입력 {call.prompt_tokens}")
        for r in (r for r in run.tool_runs if r.turn == call.turn):
            print(f"    tool {r.call.name}({r.call.arguments}) -> {r.result.content}")
    if run.answer is not None:
        print(f"  답: {run.answer}")
    else:
        print(f"  멈춤: {run.stopped}")
    for i in run.interrupts:
        print(f"  interrupt: {i.to_json()}")


def events() -> None:
    """ask 정책의 r-1을 이벤트로 만들어 화면 쪽에 차례로 적용한다."""
    result, _ = run_mail(ASK_POLICY)
    screen = agui.Screen()
    for n, event in enumerate(run_events(result, "r-1"), 1):
        print(f"{n:>2} | {event['type']} | {screen.apply(event)}")


def mail(args: argparse.Namespace) -> None:
    """메일 예제를 정책 하나로 돌린다. interrupt로 멈추면 --answer로 r-2를 이어 간다."""
    policy = POLICIES[args.policy]
    r1, s = run_mail(policy)
    print_run(f"r-1 policy={args.policy}", r1)
    if r1.stopped == "interrupt":
        run_input = _answer(args.answer, [i.id for i in r1.interrupts])
        print(f"  다음 run 입력: {run_input}")
        try:
            print_run("r-2", resume_mail(r1, s, run_input, policy))
        except ResumeError as e:
            print(f"  r-2 시작 전에 막음: {e}")
    print(f"  실제로 보낸 메일: {s.outbox.sent}")


def _answer(answer: str, interrupt_ids: list[str]) -> dict:
    if answer == "missing":
        return {"threadId": THREAD, "runId": "r-2", "resume": []}
    if answer == "cancel":
        resume = [{"interruptId": i, "status": "cancelled"} for i in interrupt_ids]
        return {"threadId": THREAD, "runId": "r-2", "resume": resume}
    return resume_input(THREAD, "r-2", {i: answer == "yes" for i in interrupt_ids})


def sizes() -> None:
    """받는 사람 n명에 한 명을 더할 때 두 이벤트의 바이트."""
    print("받는 사람 | snapshot 바이트 | delta 바이트 | 배")
    for n in SIZES_N:
        snap, delta = recipient_sizes(n)
        print(f"{n:>8} | {snap:>15} | {delta:>12} | {snap / delta:.1f}")


def main(argv: list[str] | None = None) -> None:
    """인자를 읽어 예제 하나를 돌린다."""
    p = argparse.ArgumentParser(description="step03: 정책과 사람의 승인")
    sub = p.add_subparsers(dest="demo", required=True)
    sub.add_parser("events", help="AG-UI 이벤트 14개")
    m = sub.add_parser("mail", help="회의 요약 메일(숨은 주소가 든 회의록)")
    m.add_argument("--policy", choices=list(POLICIES), default="ask")
    m.add_argument("--answer", choices=["yes", "no", "missing", "cancel"], default="no")
    sub.add_parser("sizes", help="snapshot과 delta의 바이트")
    args = p.parse_args(argv)
    if args.demo == "events":
        events()
    elif args.demo == "mail":
        mail(args)
    else:
        sizes()


if __name__ == "__main__":
    main()
