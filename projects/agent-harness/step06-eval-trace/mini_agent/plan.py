"""같은 질문을 ReAct, ReWOO, Plan-and-Execute로 풀고 LLM 호출 수와 입력 token을 비교한다.

- ReAct: 도구 결과(Observation)를 볼 때마다 LLM을 부른다. 호출마다 머리와 지난 기록을 다시 읽는다.
- ReWOO(Xu et al., 2023, https://arxiv.org/abs/2305.18323): Planner가 계획 전체를 한 번에 쓰고,
  Worker가 LLM 없이 도구를 차례로 돌리고, Solver가 한 번 답한다. LLM 호출은 늘 두 번이다.
- Plan-and-Execute: 계획을 세우고 단계마다 실행한 뒤 계획을 다시 본다(replan).
  LangGraph 튜토리얼 「Plan-and-Execute」(langchain-ai/langgraph 0.3.0 태그,
  docs/docs/tutorials/plan-and-execute/plan-and-execute.ipynb)의 구조를 호출 수만 따라 했다.

가짜 모델 셋(fruit_actor, fruit_planner, fruit_solver)은 prompt의 마지막 질문 줄과 기록을 읽고
정해진 꼴로 답한다. 출력 글자는 짝 글 「계획을 먼저 세우고 실행하면 무엇이 달라질까?」의 손으로 쓴
출력과 같다. 그래서 입력 token이 글의 표와 같게 나온다.
줄인 것: 실제 Planner는 계획을 자유 글로 쓰고 Worker가 정규식으로 읽다가 실패하기도 한다.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from mini_agent.prompts import (
    PLANNER_CONTEXT,
    PLANNER_EXEMPLAR,
    REACT_CONTEXT,
    REACT_EXEMPLAR,
    SOLVER_CONTEXT,
)
from mini_agent.shop import SHOP_PRICES, parse_items, question, shop_tools
from mini_agent.textloop import Counter, TextCall, TextRun, call, run_text_react, step_text

# Planner 출력 한 줄: "Plan: 사과 한 개 값을 찾는다. #E1 = Price[사과]".
PLAN_LINE = re.compile(r"Plan: (.*?) (#E\d+) = (\w+)\[(.*)\]")
# Solver 입력의 증거 줄: "#E3 = 8600". 계획 줄은 "Plan:"으로 시작하므로 줄 머리가 #E인 것만 받는다.
EVIDENCE_LINE = re.compile(r"^#E\d+ = (\S+)$", re.MULTILINE)
OBSERVATION_LINE = re.compile(r"Observation \d+: (.*)")


def last_question(prompt: str) -> tuple[str, str]:
    """prompt의 마지막 "질문:" 줄과 그 뒤의 글자. 예시의 질문(연필, 공책)은 건너뛴다."""
    q_line, _, rest = prompt[prompt.rindex("질문:") :].partition("\n")
    return q_line, rest


def fruit_actor(prompt: str) -> str:
    """ReAct 가짜 모델. 과일마다 Price, 다음에 Calculator, 다음에 Finish를 쓴다."""
    q_line, trace = last_question(prompt)
    items = parse_items(q_line)
    seen = OBSERVATION_LINE.findall(trace)
    step = len(seen) + 1
    if len(seen) < len(items):
        fruit = items[len(seen)][0]
        return step_text(step, f"{fruit} 한 개 값을 알아야 한다.", "Price", fruit)
    if len(seen) == len(items):
        expr = " + ".join(f"{c}*{v}" for (_, c), v in zip(items, seen, strict=True))
        return step_text(step, "개수만큼 곱해 모두 더한다.", "Calculator", expr)
    return step_text(step, f"모두 {seen[-1]}원이다.", "Finish", f"{seen[-1]}원")


def react_head(n: int) -> str:
    """ReAct 호출마다 맨 앞에 다시 넣는 글자: 지시문, 도구 설명, 예시, 질문."""
    return REACT_CONTEXT + REACT_EXEMPLAR + question(n)


def run_react(n: int, count: Counter) -> TextRun:
    """과일 n종 질문을 ReAct로 푼다. LLM 호출은 n+2번(Price n번, Calculator, Finish)."""
    return run_text_react(fruit_actor, shop_tools(), react_head(n), count)


def fruit_planner(prompt: str) -> str:
    """ReWOO Planner 가짜 모델. 과일마다 Price 한 줄, 마지막에 #E 변수로 된 Calculator 한 줄."""
    items = parse_items(last_question(prompt)[0])
    lines = [
        f"Plan: {f} 한 개 값을 찾는다. #E{i} = Price[{f}]" for i, (f, _) in enumerate(items, 1)
    ]
    expr = " + ".join(f"{c}*#E{i}" for i, (_, c) in enumerate(items, 1))
    lines.append(f"Plan: 개수만큼 곱해 모두 더한다. #E{len(items) + 1} = Calculator[{expr}]")
    return "\n".join(lines) + "\n"


def fruit_solver(prompt: str) -> str:
    """ReWOO Solver 가짜 모델. 마지막 증거를 답으로 쓴다."""
    return f"모두 {EVIDENCE_LINE.findall(prompt)[-1]}원이다.\n"


def worker(plan: str, tools: Mapping[str, Callable[[str], str]]) -> dict[str, str]:
    """계획을 위에서부터 읽어 #E 변수를 앞 결과로 바꾸고 도구를 돌린다. LLM은 부르지 않는다.

    Returns:
        변수 이름 → 결과 글자. {"#E1": "1200", "#E2": "2500", "#E3": "8600"}.
    Raises:
        ValueError: 도구가 인자를 계산하지 못할 때(예: "3*1200 + 2*품절").
    """
    evidence: dict[str, str] = {}
    for _, var, name, arg in PLAN_LINE.findall(plan):
        for known, value in evidence.items():
            # "#E1"이 "#E10"의 앞부분을 바꾸지 않게 뒤에 숫자가 없을 때만 바꾼다.
            arg = re.sub(re.escape(known) + r"(?!\d)", value, arg)
        evidence[var] = tools[name](arg)
    return evidence


@dataclass
class RewooRun:
    """ReWOO 한 번의 결과. calls는 Planner와 Solver 두 개다."""

    calls: list[TextCall] = field(default_factory=list)
    plan: str = ""
    evidence: dict[str, str] = field(default_factory=dict)
    answer: str = ""

    @property
    def prompt_tokens(self) -> list[int]:
        """호출마다의 입력 token."""
        return [c.prompt_tokens for c in self.calls]


def planner_head(n: int) -> str:
    """Planner 입력: 지시문, 도구 설명, 예시, 질문. 한 번만 읽는다."""
    return PLANNER_CONTEXT + PLANNER_EXEMPLAR + question(n)


def run_rewoo(n: int, count: Counter, prices: Mapping[str, int | None] = SHOP_PRICES) -> RewooRun:
    """과일 n종 질문을 ReWOO로 푼다. Planner → Worker → Solver."""
    run = RewooRun()
    run.plan, planned = call(fruit_planner, planner_head(n), "planner", count)
    run.calls.append(planned)
    run.evidence = worker(run.plan, shop_tools(prices))
    filled = run.plan + "".join(f"{k} = {v}\n" for k, v in run.evidence.items())
    run.answer, solved = call(fruit_solver, SOLVER_CONTEXT + question(n) + filled, "solver", count)
    run.calls.append(solved)
    return run
