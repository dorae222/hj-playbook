"""`python -m mini_agent <예제>`로 step04의 예제를 돌려 기록을 찍는다.

예:
    python -m mini_agent session              # S1 세 호출과 S2 첫 호출의 입력 token: 37, 75, 113 / 45
    python -m mini_agent window               # 한도 100에서 truncation과 compaction
    python -m mini_agent fit                  # 실제 한도에 들어가는 턴 수: 1091, 217
    python -m mini_agent memory               # S1에서 적은 메모리 세 층과 S2 세 방식의 입력 token
    python -m mini_agent memory --keep memo.jsonl   # 메모리 파일을 지우지 않고 남긴다

step03까지의 예제(events, mail, sizes)는 step03 폴더에서 돌린다. 코드는 이 폴더에도 그대로 있다.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from mini_agent.memory import KINDS, MemoryFile, item_tokens, of_kind
from mini_agent.messages import Message, system, user
from mini_agent.session import (
    BASE_SYSTEM,
    S1_TURNS,
    S2_TURNS,
    ChatSession,
    contains,
    s1_messages,
    session_llm,
)
from mini_agent.tokens import TokenTable
from mini_agent.two_sessions import STRATEGIES, compare_s2, run_s1
from mini_agent.window import (
    DEMO_WINDOW,
    QWEN3_8B_MAX_POSITION,
    QWEN3_8B_PROMPT_BUDGET,
    Fitted,
    compact_oldest,
    estimate_without_turns,
    generation_prompt_cost,
    mean_turn_cost,
    message_costs,
    truncate_oldest,
    turns_that_fit,
)

# 기억을 확인하는 두 말. 「Agent는 왜 지난 세션의 일을 모를까?」의 표와 같다.
PROBES = ("마포구", "두 마리")


def third_call_messages() -> list[Message]:
    """S1 셋째 호출에 보내는 목록: system, 두 턴, 셋째 질문."""
    return [system(BASE_SYSTEM), *s1_messages(2), user(S1_TURNS[2][0])]


def session() -> None:
    """S1 세 호출과 S2 첫 호출. 목록에 무엇이 들었고 모델이 몇 token을 읽는지."""
    s1 = run_s1(turns=3)
    s2 = ChatSession(session_llm())
    s2.say(S2_TURNS[0][0])
    print("세션 호출 메시지수 입력token " + " ".join(f"'{w}'" for w in PROBES))
    for name, s in (("S1", s1), ("S2", s2)):
        for n, (sent, tokens) in enumerate(zip(s.sent, s.prompt_tokens, strict=True), 1):
            seen = " ".join(str(contains(sent, w)) for w in PROBES)
            print(f"{name} {n} {len(sent)} {tokens} {seen}")
    print(f"S1 세 호출 입력 합: {sum(s1.prompt_tokens)}")
    counter = TokenTable()
    costs = message_costs(third_call_messages(), counter)
    print(
        f"메시지별 token(앞뒤 렌더 차이): {costs}, generation prompt {generation_prompt_cost(counter)}"
    )


def print_fitted(label: str, f: Fitted) -> None:
    """한도에 맞춘 결과 한 덩어리."""
    seen = ", ".join(f"'{w}' {contains(f.messages, w)}" for w in PROBES)
    extra = f", 요약 호출 {f.extra_calls}번(입력 {f.extra_tokens})" if f.extra_calls else ""
    print(f"[{label}] {f.before} -> {f.after}, 뺀 턴 {[t[0].content for t in f.dropped]}{extra}")
    print(f"  자른 뒤 {seen}")


def window() -> None:
    """한도 100에서 셋째 호출을 줄이는 두 방법."""
    counter = TokenTable()
    messages = third_call_messages()
    print(f"설명용 한도: {DEMO_WINDOW}")
    print(
        f"글의 셈(메시지별 수를 더함): 첫 턴을 빼면 {estimate_without_turns(messages, 1, counter)}"
    )
    print_fitted("truncation", truncate_oldest(messages, DEMO_WINDOW, counter))
    compacted = compact_oldest(messages, DEMO_WINDOW, counter)
    print_fitted("compaction", compacted)
    print("  compaction 뒤 system:")
    for line in compacted.messages[0].content.splitlines():
        print(f"    {line}".rstrip())


def fit() -> None:
    """Qwen3-8B의 한도에 이 대화가 몇 턴 들어가는가."""
    counter = TokenTable()
    fixed = counter.count([system(BASE_SYSTEM)])
    per_turn = mean_turn_cost(third_call_messages(), counter)
    print(f"system + generation prompt: {fixed}, 턴 하나 평균(글의 셈): {per_turn}")
    print(
        f"입력 자리 {QWEN3_8B_PROMPT_BUDGET}: {turns_that_fit(QWEN3_8B_PROMPT_BUDGET, fixed, per_turn)}턴"
    )
    print(
        f"출력 자리 없이 {QWEN3_8B_MAX_POSITION}: {turns_that_fit(QWEN3_8B_MAX_POSITION, fixed, per_turn)}턴"
    )


def memory(keep: Path | None) -> None:
    """S1에서 메모리를 파일에 적고, 그 파일로 S2를 세 방식으로 연다."""
    with tempfile.TemporaryDirectory() as tmp:
        path = keep or Path(tmp) / "memo.jsonl"
        rows = compare_s2(path)
        items = MemoryFile(path).load()
    counter = TokenTable()
    print("== S1이 끝난 뒤 메모리 파일의 항목")
    for kind in KINDS:
        xs = of_kind(items, kind)
        tokens = item_tokens(xs, counter)
        print(
            f"{kind:<10} {len(xs)}개, 적은 턴 {[i.turn for i in xs]}, token {tokens} 합 {sum(tokens)}"
        )
    print("\n== S2 호출마다의 입력 token")
    print("호출 질문 | 넣은 메모리 | " + " | ".join(STRATEGIES))
    for r in rows:
        print(
            f"{r.call} {r.question} | {', '.join(r.layers)} | "
            + " | ".join(str(r.tokens[s]) for s in STRATEGIES)
        )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="step04: 세션, context window, 메모리")
    sub = p.add_subparsers(dest="demo", required=True)
    sub.add_parser("session", help="세션 목록과 호출마다의 입력 token")
    sub.add_parser("window", help="한도를 넘을 때 truncation과 compaction")
    sub.add_parser("fit", help="실제 한도에 들어가는 턴 수")
    m = sub.add_parser("memory", help="메모리 세 층과 S2 세 방식")
    m.add_argument("--keep", type=Path, default=None, help="메모리 파일을 이 경로에 남긴다")
    args = p.parse_args(argv)
    if args.demo == "memory":
        memory(args.keep)
    else:
        {"session": session, "window": window, "fit": fit}[args.demo]()


if __name__ == "__main__":
    main()
