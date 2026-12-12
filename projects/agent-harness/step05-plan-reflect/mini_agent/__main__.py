"""`python -m mini_agent <예제>`로 step05의 예제를 돌려 기록을 찍는다.

예:
    python -m mini_agent plan        # 과일 2종 질문의 ReAct 기록과 ReWOO 계획. 입력 token 1250 대 384
    python -m mini_agent scale       # 과일 2, 3, 5, 10종에서 두 방식의 호출 수와 입력 token
    python -m mini_agent soldout     # 배가 품절일 때 ReWOO와 Plan-and-Execute
    python -m mini_agent reflexion   # trial 두 번과 reflection, memory 네 가지의 입력 token

step04까지의 예제(session, window, memory 등)는 그 단계 폴더에서 돌린다. 코드는 이 폴더에도 그대로 있다.
"""

from __future__ import annotations

import argparse

from mini_agent.plan import run_react, run_rewoo
from mini_agent.plan_compare import (
    SCALE_SIZES,
    repeated_head,
    run_plan_execute,
    scale_row,
    sold_out_rewoo,
)
from mini_agent.reflexion import ANSWER_KEY, REFLECTION, compare_memory, evaluator, run_reflexion
from mini_agent.shop import SHOP_PRICES
from mini_agent.textloop import TextRun, o200k


def outputs_of(run: TextRun) -> list[int]:
    """호출마다의 출력 token."""
    return [c.output_tokens for c in run.calls]


def plan() -> None:
    """과일 2종 질문 하나를 두 방식으로 푼 기록과 호출마다의 token."""
    count = o200k()
    react, rewoo = run_react(2, count), run_rewoo(2, count)
    print("== ReAct 기록 ==")
    print(react.scratch, end="")
    print("== ReWOO 계획과 증거 ==")
    print(rewoo.plan, end="")
    print("".join(f"{k} = {v}\n" for k, v in rewoo.evidence.items()), end="")
    print("Solver:", rewoo.answer.strip())
    print()
    for name, ins, outs in (
        ("ReAct", react.prompt_tokens, outputs_of(react)),
        ("ReWOO", rewoo.prompt_tokens, [c.output_tokens for c in rewoo.calls]),
    ):
        print(f"{name} 입력 {ins} 합 {sum(ins)} | 출력 {outs} 합 {sum(outs)}")
    head, again, share = repeated_head(2, count)
    print(f"ReAct가 다시 읽은 머리: {head} x {len(react.calls)} = {again} ({share:.1%})")


def scale() -> None:
    """과일 종류를 늘리면 두 방식의 차이가 어떻게 벌어지는지."""
    count = o200k()
    print(f"{'kinds':>5} {'tools':>5} {'ReAct':>12} {'ReWOO':>10} {'ratio':>6}")
    for n in SCALE_SIZES:
        r = scale_row(n, count)
        react = f"{r.react_calls}/{r.react_tokens}"
        rewoo = f"{r.rewoo_calls}/{r.rewoo_tokens}"
        print(f"{r.n:>5} {r.tool_calls:>5} {react:>12} {rewoo:>10} {r.ratio:>6.2f}")


def soldout() -> None:
    """배가 품절일 때. ReWOO는 계획대로 계산하다 멈추고, Plan-and-Execute는 계획을 고친다."""
    print("ReWOO Worker가 계산하지 못한 식:", sold_out_rewoo())
    for label, prices in (("가격표 그대로", SHOP_PRICES), ("배 품절", {**SHOP_PRICES, "배": None})):
        run = run_plan_execute(prices)
        print(f"Plan-and-Execute ({label}): LLM 호출 {len(run.calls)}, 답 {run.answer}")
        for desc, result in run.done:
            print(f"  {desc} -> {result}")


def reflexion() -> None:
    """trial 1이 틀리고, reflection을 memory에 넣은 trial 2가 맞힌다."""
    count = o200k()
    run = run_reflexion(count)
    for i, trial in enumerate(run.trials, 1):
        verdict = "맞음" if evaluator(trial.answer) else "틀림"
        print(f"== trial {i} ==")
        print(trial.scratch, end="")
        print(f"Evaluator: 답 {trial.answer} / 정답 {ANSWER_KEY} -> {verdict}")
        print(f"입력 token {trial.prompt_tokens} 합 {sum(trial.prompt_tokens)}")
        if i <= len(run.reflections):
            rec = run.reflections[i - 1]
            print(f"Reflection (입력 {rec.prompt_tokens}, 출력 {rec.output_tokens}): {REFLECTION}")
    print(f"LLM 호출 {run.calls}, 입력 token {run.prompt_tokens}")
    print()
    print(f"{'memory':<24}{'memory token':>13}{'trial 2 input':>14}{'extra':>7}")
    for row in compare_memory(count):
        print(f"{row.name:<24}{row.memory_tokens:>13}{row.trial_tokens:>14}{row.extra:>7}")


EXAMPLES = {"plan": plan, "scale": scale, "soldout": soldout, "reflexion": reflexion}


def main(argv: list[str] | None = None) -> None:
    """명령줄 진입점."""
    parser = argparse.ArgumentParser(
        prog="python -m mini_agent", description=__doc__.splitlines()[0]
    )
    parser.add_argument("example", choices=sorted(EXAMPLES))
    EXAMPLES[parser.parse_args(argv).example]()


if __name__ == "__main__":
    main()
