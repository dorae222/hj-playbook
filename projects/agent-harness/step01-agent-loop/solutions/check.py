"""step01 과제의 답을 코드로 확인한다. 단계 폴더에서 `python -m solutions.check`로 돌린다."""

from __future__ import annotations

from mini_agent.llm import FakeLLM, Rule, tool_results
from mini_agent.loop import run_agent
from mini_agent.messages import system, user
from mini_agent.scenarios import (
    AGENT_SYSTEM,
    QUERY_A,
    TOK_LOOKUP_RESULT,
    TOK_SYSTEM_TOOLS,
    TOK_TOOL_CALL,
    TOK_USER,
    agent_rules,
    assumed_cost,
    order_tools,
    run_agent_query,
    run_long_task,
)

# 과제 2: 첫 호출 입력과 호출마다 늘어나는 양
FIRST_INPUT = TOK_SYSTEM_TOOLS + TOK_USER  # 430
STEP_GROWTH = TOK_TOOL_CALL + TOK_LOOKUP_RESULT  # 145
BUDGET = 100_000
MAX_K_CHECKED = 30

# 과제 3: 이만큼 실패하면 포기한다
GIVE_UP_AFTER = 2
TIMEOUT_MAX_TURNS = 5


def exercise1() -> None:
    """max_turns를 줄이면 답 없이 환불만 남는 경우가 있다."""
    print("과제 1: max_turns | 호출 | 입력 합 | tool | 답")
    expected = {1: 430, 2: 1005, 3: 1665, 4: 1665}
    for max_turns, total in expected.items():
        run = run_agent_query(QUERY_A, max_turns=max_turns)
        print(
            f"  {max_turns} | {len(run.calls)} | {run.total_prompt_tokens} | "
            f"{run.tools_called()} | {run.answer is not None}"
        )
        assert run.total_prompt_tokens == total
    half_done = run_agent_query(QUERY_A, max_turns=2)
    # 환불은 했는데 답이 없다.
    assert "refund" in half_done.tools_called() and half_done.answer is None


def last_input(k: int) -> int:
    """긴 작업의 마지막 호출 입력: 430 + 145k."""
    return FIRST_INPUT + STEP_GROWTH * k


def total_input(k: int) -> int:
    """긴 작업의 입력 합: (k+1)·430 + 145·k(k+1)/2."""
    return (k + 1) * FIRST_INPUT + STEP_GROWTH * k * (k + 1) // 2


def exercise2() -> None:
    """식과 실행이 같은지 보고, 합이 처음 BUDGET을 넘는 k를 찾는다."""
    for k in range(1, MAX_K_CHECKED + 1):
        run = run_long_task(k)
        assert run.prompt_tokens[-1] == last_input(k)
        assert run.total_prompt_tokens == total_input(k)
    k = 1
    while total_input(k) <= BUDGET:
        k += 1
    print(f"과제 2: 식이 k=1~{MAX_K_CHECKED}에서 맞다. 합이 처음 {BUDGET:,}을 넘는 k = {k}")
    print(f"  k={k - 1}: {total_input(k - 1):,}, k={k}: {total_input(k):,}")
    assert k == 34


def exercise3() -> None:
    """실패가 두 번이면 사과하고 답하는 줄을 '다시 조회' 줄 위에 넣는다."""
    give_up = Rule(
        "실패가 두 번이면 답",
        lambda ms: sum(m.is_error for m in tool_results(ms, "get_order")) >= GIVE_UP_AFTER,
        lambda ms: ("주문 서버가 응답하지 않습니다. 잠시 뒤에 다시 물어봐 주세요.", []),
    )
    rules = agent_rules()
    rules.insert(1, give_up)
    llm = FakeLLM(rules, assumed_cost())
    start = [system(AGENT_SYSTEM), user(QUERY_A)]
    run = run_agent(llm, order_tools(timeout=True), start, max_turns=TIMEOUT_MAX_TURNS)
    print(f"과제 3: 호출 {run.prompt_tokens}, 합 {run.total_prompt_tokens}, 답 {run.answer!r}")
    assert run.prompt_tokens == [430, 495, 560]
    assert run.total_prompt_tokens == 1485
    assert 2800 - run.total_prompt_tokens == 1315


def main() -> None:
    """세 과제의 답을 차례로 확인한다."""
    exercise1()
    exercise2()
    exercise3()
    print("모두 맞다.")


if __name__ == "__main__":
    main()
