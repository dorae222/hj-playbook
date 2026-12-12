"""ReAct와 ReWOO의 비교 표, 계획이 어긋나는 경우, Plan-and-Execute의 호출 수.

짝 글 「계획을 먼저 세우고 실행하면 무엇이 달라질까? (Plan-and-Solve와 ReWOO)」의 표를 만든다.
- 과일 종류를 2, 3, 5, 10으로 늘리면 ReAct의 입력 token은 단계 수의 제곱에 가깝게,
  ReWOO는 단계 수에 비례해 는다.
- 배가 품절이면 ReWOO Worker는 계획에 없는 경우라 계산하지 못한다.
- Plan-and-Execute는 단계마다 계획을 다시 보므로 품절을 받아들이지만 호출이 늘어난다.

논문 값의 출처:
- ReWOO Table 2(HotpotQA, GPT-3.5): 평균 token ReAct 9795.1, ReWOO 1986.2, 평균 step 4.97, 4.45.
  https://arxiv.org/abs/2305.18323
- Plan-and-Solve Table 6(GSM8K 100문제 중 틀린 것, text-davinci-003). Wang et al., ACL 2023.
  https://arxiv.org/abs/2305.04091
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from mini_agent.plan import fruit_planner, planner_head, run_react, run_rewoo, worker
from mini_agent.shop import SHOP_PRICES, SOLD_OUT, calculator, price_tool
from mini_agent.textloop import Counter

# 글의 비교 표에 쓴 과일 종류 수.
SCALE_SIZES = (2, 3, 5, 10)

# ReWOO Table 2, HotpotQA. 질문 하나의 평균 token과 평균 step.
REWOO_PAPER_TOKENS = {"ReAct": 9795.1, "ReWOO": 1986.2}
REWOO_PAPER_STEPS = {"ReAct": 4.97, "ReWOO": 4.45}
# Plan-and-Solve Table 6: (틀린 문제, 계산 실수, 빠뜨린 단계, 잘못 이해함).
PS_ERROR_TABLE = {"Zero-shot CoT": (46, 7, 12, 27), "PS": (43, 7, 10, 26)}


@dataclass(frozen=True)
class ScaleRow:
    """과일 n종 질문 하나에서 두 방식의 호출 수와 입력 token 합."""

    n: int
    tool_calls: int
    react_calls: int
    react_tokens: int
    rewoo_calls: int
    rewoo_tokens: int

    @property
    def ratio(self) -> float:
        """ReAct 입력 token / ReWOO 입력 token."""
        return self.react_tokens / self.rewoo_tokens


def scale_row(n: int, count: Counter) -> ScaleRow:
    """과일 n종으로 두 방식을 돌려 표 한 줄을 만든다. 도구 호출은 Price n번 + Calculator 한 번."""
    react, rewoo = run_react(n, count), run_rewoo(n, count)
    # 두 방식이 같은 값을 냈는지 본다. ReAct는 Finish[8600원], ReWOO는 마지막 증거 8600.
    if react.answer != f"{rewoo.evidence[f'#E{n + 1}']}원":
        raise AssertionError(f"두 방식의 답이 다르다: {react.answer} / {rewoo.answer}")
    return ScaleRow(
        n=n,
        tool_calls=n + 1,
        react_calls=len(react.calls),
        react_tokens=sum(react.prompt_tokens),
        rewoo_calls=len(rewoo.calls),
        rewoo_tokens=sum(rewoo.prompt_tokens),
    )


def repeated_head(n: int, count: Counter) -> tuple[int, int, float]:
    """ReAct가 호출마다 다시 읽는 머리: (머리 token, 머리 × 호출 수, 입력 전체에서의 몫)."""
    run = run_react(n, count)
    head = run.prompt_tokens[0]  # 첫 호출의 입력은 머리뿐이다(기록이 아직 없다).
    again = head * len(run.calls)
    return head, again, again / sum(run.prompt_tokens)


def sold_out_rewoo(fruits: int = 2) -> str:
    """배가 품절일 때 ReWOO Worker가 멈추는 식을 돌려준다. "3*1200 + 2*품절"."""
    prices: dict[str, int | None] = {**SHOP_PRICES, "배": None}
    try:
        worker(
            fruit_planner(planner_head(fruits)),
            {"Price": price_tool(prices), "Calculator": calculator},
        )
    except ValueError as e:
        return str(e)
    raise AssertionError("품절인데 Worker가 멈추지 않았다")


# ---- Plan-and-Execute ----

# 실행 한 단계에 드는 LLM 호출. 튜토리얼은 단계마다 작은 ReAct agent를 쓰므로
# 도구를 부르는 호출 한 번과 결과를 보고 끝내는 호출 한 번, 적어도 두 번이다.
EXECUTOR_CALLS_PER_STEP = 2
# 단계 하나를 마칠 때마다 계획을 다시 보는 호출.
REPLAN_CALLS_PER_STEP = 1

PlanStep = tuple[str, str, str]  # (할 일, 도구 이름, 인자). 인자에는 #E 변수가 들어갈 수 있다.
FRUIT_PLAN: tuple[PlanStep, ...] = (
    ("사과 한 개 값을 찾는다", "Price", "사과"),
    ("배 한 개 값을 찾는다", "Price", "배"),
    ("개수만큼 곱해 모두 더한다", "Calculator", "3*#E1 + 2*#E2"),
)
# 품절을 본 replanner가 남은 단계를 바꿔 쓰는 단계(글의 예).
APPLES_ONLY: PlanStep = ("사과 3개 값만 계산하고 배는 품절이라고 알린다", "Calculator", "3*#E1")


@dataclass
class PlanExecuteRun:
    """Plan-and-Execute 한 번. calls는 호출마다 맡은 일("planner", "executor", "replanner")."""

    calls: list[str] = field(default_factory=list)
    done: list[tuple[str, str]] = field(default_factory=list)
    answer: str = ""


def replan(rest: list[PlanStep], result: str) -> list[PlanStep]:
    """replanner 가짜 모델. 방금 결과가 품절이면 남은 단계를 사과 값만 내는 한 단계로 바꾼다."""
    return [APPLES_ONLY] if result == SOLD_OUT and rest else rest


def run_plan_execute(prices: Mapping[str, int | None] = SHOP_PRICES) -> PlanExecuteRun:
    """계획 → (실행 → 다시 보기)를 단계마다 되풀이한다. 마지막 다시 보기가 답을 낸다."""
    run = PlanExecuteRun(calls=["planner"])
    todo, results = list(FRUIT_PLAN), {}
    tools = {"Price": price_tool(prices), "Calculator": calculator}
    while todo:
        desc, name, arg = todo.pop(0)
        for var, value in results.items():
            arg = arg.replace(var, value)  # 단계가 셋뿐이라 #E1과 #E10이 겹칠 일이 없다.
        result = tools[name](arg)
        results[f"#E{len(results) + 1}"] = result
        run.calls += ["executor"] * EXECUTOR_CALLS_PER_STEP + ["replanner"] * REPLAN_CALLS_PER_STEP
        run.done.append((desc, result))
        todo = replan(todo, result)
    sold_out = any(r == SOLD_OUT for _, r in run.done)
    run.answer = f"{run.done[-1][1]}원" + (" (배는 품절)" if sold_out else "")
    return run
