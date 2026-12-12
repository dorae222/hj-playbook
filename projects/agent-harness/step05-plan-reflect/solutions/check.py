"""step05 과제의 답을 코드로 확인한다. 단계 폴더에서 `python -m solutions.check`로 돌린다."""

from __future__ import annotations

from mini_agent.plan_compare import (
    EXECUTOR_CALLS_PER_STEP,
    REPLAN_CALLS_PER_STEP,
    scale_row,
)
from mini_agent.reflexion import REFLECTION, TRIAL2, format_reflections, run_trial
from mini_agent.textloop import o200k

# 과제 1: 과일 종류 2~10을 모두 돌린다.
KINDS = range(2, 11)
# 과제 2: Plan-and-Execute의 단계 수.
PLAN_STEPS = (3, 5, 11)
# 과제 3: memory에 쌓인 reflection 수. 논문은 1~3개로 자른다(Ω).
REFLECTION_COUNTS = (1, 2, 3)


def exercise1() -> list[tuple[int, int, int, float]]:
    """과일 n종마다 (n, ReAct 입력, ReWOO 입력, 배율)."""
    count = o200k()
    rows = [scale_row(n, count) for n in KINDS]
    return [(r.n, r.react_tokens, r.rewoo_tokens, round(r.ratio, 2)) for r in rows]


def plan_execute_calls(steps: int, executor: int = EXECUTOR_CALLS_PER_STEP) -> int:
    """계획 한 번 + 단계마다 (실행 호출 + 다시 보기 호출)."""
    return 1 + steps * (executor + REPLAN_CALLS_PER_STEP)


def exercise2() -> list[tuple[int, int, int, int]]:
    """단계 수마다 (단계, ReAct 호출, Plan-and-Execute 호출(실행 2번), 실행 1번일 때)."""
    # 과일 문제에서 단계 = 도구 호출 = 과일 종류 + 1. ReAct 호출은 도구 호출 + Finish 한 번.
    return [
        (k, k + 1, plan_execute_calls(k), plan_execute_calls(k, executor=1)) for k in PLAN_STEPS
    ]


def exercise3() -> list[tuple[int, int, int]]:
    """같은 reflection을 k개 쌓았을 때 (k, memory token, trial 2 입력 합)."""
    count = o200k()
    out = []
    for k in REFLECTION_COUNTS:
        memory = format_reflections([REFLECTION] * k)
        out.append((k, count(memory), sum(run_trial(memory, count, TRIAL2).prompt_tokens)))
    return out


def main() -> None:
    """세 과제의 답을 찍고 answers.md의 값과 맞춰 본다."""
    one = exercise1()
    for row in one:
        print("과제 1:", row)
    first_over_5 = next(n for n, *_, ratio in one if ratio >= 5)
    assert first_over_5 == 5, "배율이 처음 5를 넘는 과일 종류"
    react = [r for _, r, _, _ in one]
    steps = [b - a for a, b in zip(react, react[1:], strict=False)]
    assert all(b > a for a, b in zip(steps, steps[1:], strict=False)), (
        "ReAct 입력의 증가 폭이 계속 커진다"
    )
    rewoo = [w for _, _, w, _ in one]
    grow = [b - a for a, b in zip(rewoo, rewoo[1:], strict=False)]
    assert grow == [45, 41, 54, 46, 45, 45, 46, 46], (
        "ReWOO는 과일 한 종에 계획 한 줄과 증거 한 줄씩"
    )
    assert steps == [417, 448, 521, 547, 586, 627, 671, 713], "ReAct는 한 종 늘 때마다 더 많이 는다"

    two = exercise2()
    print("과제 2:", two)
    assert two == [(3, 4, 10, 7), (5, 6, 16, 11), (11, 12, 34, 23)], "Plan-and-Execute 호출 수"

    three = exercise3()
    print("과제 3:", three)
    assert [m for _, m, _ in three] == [97, 155, 213], (
        "reflection 하나에 58 token씩 는다(본문 57 + 줄머리)"
    )
    assert [t for *_, t in three] == [2259, 2549, 2839], "trial 2 입력은 58 x 5 = 290씩 는다"
    print("모두 맞다.")


if __name__ == "__main__":
    main()
