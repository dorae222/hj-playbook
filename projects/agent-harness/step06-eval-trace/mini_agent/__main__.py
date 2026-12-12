"""`python -m mini_agent <예제>`로 step06의 예제를 돌려 기록을 찍는다.

예:
    python -m mini_agent trace       # 경우 C를 돌린 trace의 줄(JSON Lines)
    python -m mini_agent cases       # 다섯 경우의 tool 호출 점수 세 방식과 답 점수, 통과
    python -m mini_agent rouge       # ROUGE가 문장을 쪼갠 낱말과 영어 답의 ROUGE-1
    python -m mini_agent turns       # 세 턴 중 한 턴만 인자가 틀린 eval case
    python -m mini_agent passk       # 과제 4개 x trial 8번, agent A와 B의 pass^k와 pass@k
    python -m mini_agent gates       # median 수정안을 자기 판정 gate와 test gate로 받을 때
    python -m mini_agent served-score              # logs/의 실제 모델 trace를 다시 채점
    python -m mini_agent served --base-url URL --model NAME   # OpenAI 호환 서버로 trial을 돌린다

step05까지의 예제는 그 단계 폴더에서 돌린다. 코드는 이 폴더에도 그대로 있다.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from mini_agent.evalset import load_evalset
from mini_agent.gates import passes, run_loop, self_gate, start, test_gate
from mini_agent.passk import TAU_GPT4O_PASS1, TRIALS, table, uniform_pass_k
from mini_agent.scoring import DEFAULT_CRITERIA, Match, rouge1, rouge_tokens, score_case
from mini_agent.served_eval import LOG_PATH, SERVED_TRIALS, run_trials, score_log, served_pass_k
from mini_agent.weather_eval import EXPECTED_ANSWER, THREE_TURNS, case_traces, per_turn, run_turns

ENGLISH_EXPECTED = "Seoul is 18 degrees and partly cloudy."
ENGLISH_ANSWERS = (
    "It is 18 degrees in Seoul, partly cloudy now.",
    "Busan is 18 degrees and sunny.",
)


def trace() -> None:
    """경우 C의 trace. chat 두 번, execute_tool 두 번, invoke_agent 한 번."""
    for e in case_traces()["C 앞에 get_location 한 번 더"]:
        print(json.dumps(asdict(e), ensure_ascii=False))


def cases() -> None:
    """다섯 경우를 세 방식으로 채점하고, 기본 기준(EXACT, 1.0과 0.8)의 통과를 본다."""
    case = load_evalset()["case_seoul"]
    print("ADK 기본 기준:", DEFAULT_CRITERIA)
    print(f"{'경우':<28}{'EXACT':>6}{'IN_ORDER':>9}{'ANY_ORDER':>10}{'답':>7}  기본 기준으로")
    for label, events in case_traces().items():
        uses, answers = per_turn(events)
        by = [score_case(case, uses, answers, m) for m in Match]
        tools = "".join(f"{r.tool_score:>{w}.1f}" for r, w in zip(by, (6, 9, 10), strict=True))
        verdict = "통과" if by[0].passed else "실패"
        print(f"{label:<28}{tools}{by[0].response_score:>7.3f}  {verdict}")


def rouge() -> None:
    """한국어 문장은 숫자만 남고, 영어 문장은 낱말이 남는다."""
    answers = (
        EXPECTED_ANSWER,
        "지금 서울은 18도이고 부분적으로 흐립니다.",
        "부산은 18도, 맑음입니다.",
    )
    for text in (*answers, ENGLISH_EXPECTED):
        print(f"token {rouge_tokens(text)}  <- {text}")
    for text in ENGLISH_ANSWERS:
        r = rouge1(ENGLISH_EXPECTED, text)
        print(f"영어 ROUGE-1  P={r.precision:.3f} R={r.recall:.3f} F={r.f:.3f}  <- {text}")


def turns() -> None:
    """세 턴짜리 eval case. 부산 턴의 인자만 busan이다."""
    _runs, events = run_turns(THREE_TURNS, "three")
    uses, answers = per_turn(events)
    result = score_case(load_evalset()["case_three_cities"], uses, answers)
    print("턴별 tool 호출:", [[u.short() for u in turn] for turn in uses])
    verdict = "PASSED" if result.passed else "FAILED"
    print(f"턴별 점수: {list(result.tool_per_turn)}  평균: {result.tool_score:.3f} {verdict}")


def passk() -> None:
    """글의 표와 τ-bench의 기준선."""
    print(f"{'k':>2} | pass^k A  pass^k B | pass@k A  pass@k B")
    for k, ha, hb, aa, ab in table(TRIALS):
        print(f"{k:>2} | {ha:8.4f}  {hb:8.4f} | {aa:8.4f}  {ab:8.4f}")
    base = uniform_pass_k(TAU_GPT4O_PASS1, 8)
    print(f"모든 과제가 {TAU_GPT4O_PASS1}라면 pass^8 = {TAU_GPT4O_PASS1}^8 = {base:.4f}")


def gates() -> None:
    """같은 수정안 여섯 개를 두 gate에 넣는다."""
    for name, gate in (("자기 판정 gate", self_gate), ("test gate", test_gate)):
        print(f"== {name} ==  cycle 0: 배포된 함수 통과 {passes(start)}/4")
        for c in run_loop(gate):
            mark = "받음" if c.accepted else "거절"
            print(
                f"  cycle {c.k}: 수정안 통과 {c.candidate}/4 (변화 {c.delta:+d})  {mark}"
                f"  -> 배포된 함수 통과 {c.deployed}/4"
            )


def served_score(path: Path = LOG_PATH) -> None:
    """logs/의 trace를 다시 채점한다. GPU가 필요 없다."""
    scores = score_log(path)
    for task_id, trials in scores.items():
        marks = "".join("O" if s.success else "x" for s in trials)
        tools = sum(s.tools_ok for s in trials)
        answers = sum(s.answer_ok for s in trials)
        print(
            f"{task_id}: {marks}  성공 {sum(s.success for s in trials)}/{len(trials)}"
            f"  (tool {tools}, 답 {answers})"
        )
    ks = (1, 2, 4, 8)
    print("pass^k:", "  ".join(f"k={k} {served_pass_k(scores, k):.4f}" for k in ks))


def served(base_url: str, model: str, trials: int, out: Path) -> None:
    """OpenAI 호환 서버로 trial을 돌려 trace를 out에 붙이고 바로 채점한다."""
    from mini_agent.openai_compat import connect

    written = run_trials(connect(base_url, model), trials=trials, out=out)
    print(f"trace {written}줄 -> {out.name}")
    served_score(out)


def main() -> None:
    """예제 이름을 받아 돌린다."""
    examples = {
        "trace": trace,
        "cases": cases,
        "rouge": rouge,
        "turns": turns,
        "passk": passk,
        "gates": gates,
        "served-score": served_score,
    }
    parser = argparse.ArgumentParser(prog="python -m mini_agent")
    parser.add_argument("example", choices=[*examples, "served"])
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--trials", type=int, default=SERVED_TRIALS)
    parser.add_argument("--out", type=Path, default=LOG_PATH)
    args = parser.parse_args()
    if args.example == "served":
        served(args.base_url, args.model, args.trials, args.out)
    else:
        examples[args.example]()


if __name__ == "__main__":
    main()
