"""`python -m mini_agent`로 글의 주문 문의 예제를 workflow와 agent로 돌려 기록을 찍는다.

예:
    python -m mini_agent                    # 문의 A: workflow 380, agent 1665
    python -m mini_agent --query B          # 환불을 바라지 않는 문의: agent 1005
    python -m mini_agent --timeout          # get_order가 늘 실패: max_turns=5에서 멈춘다
    python -m mini_agent --max-turns 3      # 멈추는 횟수를 바꾼다
    python -m mini_agent --k 2 5 10 20      # tool을 k번 부르는 긴 작업의 입력 token
"""

from __future__ import annotations

import argparse

from mini_agent.loop import RunResult
from mini_agent.scenarios import (
    LONG_TASK_KS,
    QUERY_A,
    QUERY_B,
    run_agent_query,
    run_long_task,
    run_workflow_query,
)

# 글의 timeout 예제가 쓴 최대 호출 수.
TIMEOUT_MAX_TURNS = 5


def print_run(label: str, run: RunResult) -> None:
    """실행 한 번을 호출 수, token 합, 끝난 모양과 함께 찍는다."""
    refunded = "환불 함" if "refund" in run.tools_called() else "환불 안 함"
    end = run.answer if run.answer is not None else run.stopped
    print(
        f"[{label}] LLM 호출 {len(run.calls)}번, tool 호출 {len(run.tool_runs)}번, "
        f"입력 token 합 {run.total_prompt_tokens}, {refunded}"
    )
    for call in run.calls:
        print(f"    LLM  {call.turn}번째 호출  입력 {call.prompt_tokens}")
        for tool_run in run.tool_runs:
            if tool_run.turn == call.turn:
                print(f"    tool {tool_run.call.short()}")
    print(f"    끝: {end}")


def main(argv: list[str] | None = None) -> None:
    """인자를 읽어 workflow와 agent를 돌리고 기록을 찍는다."""
    parser = argparse.ArgumentParser(description="workflow와 agent의 호출 수와 입력 token")
    parser.add_argument("--query", choices=["A", "B"], default="A", help="문의 A(환불 요청) 또는 B")
    parser.add_argument("--timeout", action="store_true", help="get_order가 늘 실패하게 한다")
    parser.add_argument("--max-turns", type=int, default=None, help="모델 호출의 최대 횟수")
    parser.add_argument("--k", type=int, nargs="*", default=None, help="긴 작업의 tool 호출 수들")
    args = parser.parse_args(argv)

    if args.k is not None:
        ks = args.k or list(LONG_TASK_KS)
        print("   k  LLM 호출  마지막 호출 입력  입력 token 합")
        for k in ks:
            run = run_long_task(k)
            print(
                f"{k:>4} {len(run.calls):>8} {run.prompt_tokens[-1]:>15} {run.total_prompt_tokens:>13}"
            )
        return

    query = QUERY_A if args.query == "A" else QUERY_B
    print(f"문의: {query}")
    if args.timeout:
        max_turns = args.max_turns or TIMEOUT_MAX_TURNS
        print_run("agent", run_agent_query(query, timeout=True, max_turns=max_turns))
        return
    print_run("workflow", run_workflow_query(query))
    if args.max_turns is None:
        print_run("agent", run_agent_query(query))
    else:
        print_run("agent", run_agent_query(query, max_turns=args.max_turns))


if __name__ == "__main__":
    main()
