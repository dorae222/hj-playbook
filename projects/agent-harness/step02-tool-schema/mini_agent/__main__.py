"""`python -m mini_agent <예제>`로 step02의 예제를 돌려 기록을 찍는다.

예:
    python -m mini_agent weather                 # 서울·도쿄 기온: prompt 204 token, 생성 42 token
    python -m mini_agent weather --show-prompt   # 모델에 들어간 prompt 글자를 그대로 찍는다
    python -m mini_agent weather --parser none   # parser를 끄면 호출이 답으로 읽힌다
    python -m mini_agent weather --harmony       # gpt-oss 꼴 글자를 hermes parser로 읽는다
    python -m mini_agent labels --script bad_value          # strict schema가 "코스피"를 막는다
    python -m mini_agent labels --script bad_value --loose  # 검사 없이 함수까지 간다
    python -m mini_agent broken                  # 매번 깨지는 tool: 답 없이 멈춘다
    python -m mini_agent order                   # step01의 주문 문의(workflow 380, agent 1665)
"""

from __future__ import annotations

import argparse

from mini_agent.hermes import parse_hermes, parse_none
from mini_agent.labels import SCRIPTS, error_count, run_broken, run_label
from mini_agent.loop import RunResult
from mini_agent.messages import user
from mini_agent.scenarios import QUERY_A, run_agent_query, run_workflow_query
from mini_agent.served import ServedLLM
from mini_agent.weather import QUESTION, qwen3_generate, run_weather, weather_tool


def print_run(label: str, run: RunResult) -> None:
    """실행 한 번을 호출마다의 token 수, tool 결과, 끝난 모양과 함께 찍는다."""
    print(
        f"[{label}] LLM 호출 {len(run.calls)}번, tool 실행 {len(run.tool_runs)}번, 실패 {error_count(run)}번"
    )
    for call in run.calls:
        print(
            f"  LLM {call.turn}번째 호출  입력 {call.prompt_tokens}  생성 {call.completion_tokens}"
        )
        for r in (r for r in run.tool_runs if r.turn == call.turn):
            print(f"    tool {r.call.name}({r.call.arguments}) -> {r.result.content}")
    end = f"답: {run.answer}" if run.answer is not None else f"멈춤: {run.stopped}"
    print(f"  {end}")


def weather(args: argparse.Namespace) -> None:
    """날씨 예제. --show-prompt면 첫 호출의 prompt 글자를 먼저 찍는다."""
    if args.show_prompt:
        llm = ServedLLM(qwen3_generate)
        llm.complete([user(QUESTION)], [weather_tool()])
        print(llm.prompts[0])
    parser = parse_none if args.parser == "none" else parse_hermes
    print_run(f"weather parser={args.parser}", run_weather(parser=parser, harmony=args.harmony))


def labels(args: argparse.Namespace) -> None:
    """헤드라인 분류 예제. 함수가 실제로 불린 인자도 찍는다."""
    run, calls = run_label(args.script, strict=not args.loose)
    print_run(f"labels {args.script} {'loose' if args.loose else 'strict'}", run)
    print(f"  함수가 실제로 받은 인자: {calls.args}")


def main(argv: list[str] | None = None) -> None:
    """인자를 읽어 예제 하나를 돌린다."""
    p = argparse.ArgumentParser(description="step02: tool schema와 parser")
    sub = p.add_subparsers(dest="demo", required=True)
    w = sub.add_parser("weather", help="서울·도쿄 기온(글 「Tool Calling은 …」)")
    w.add_argument("--parser", choices=["hermes", "none"], default="hermes")
    w.add_argument("--harmony", action="store_true", help="모델이 gpt-oss 꼴 글자를 낸다")
    w.add_argument("--show-prompt", action="store_true")
    lb = sub.add_parser("labels", help="헤드라인 분류(글 「ReAct에서 도구가 …」)")
    lb.add_argument("--script", choices=list(SCRIPTS), default="bad_value")
    lb.add_argument("--loose", action="store_true", help="인자를 검사하지 않는다")
    sub.add_parser("broken", help="매번 깨지는 tool")
    sub.add_parser("order", help="step01의 주문 문의")
    args = p.parse_args(argv)
    if args.demo == "weather":
        weather(args)
    elif args.demo == "labels":
        labels(args)
    elif args.demo == "broken":
        run, _ = run_broken()
        print_run("broken", run)
    else:
        print_run("workflow", run_workflow_query(QUERY_A))
        print_run("agent", run_agent_query(QUERY_A))


if __name__ == "__main__":
    main()
