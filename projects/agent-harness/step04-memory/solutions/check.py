"""step04 과제의 답을 코드로 확인한다. 단계 폴더에서 `python -m solutions.check`로 돌린다."""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path

from mini_agent.memory import (
    EPISODIC,
    PROCEDURAL,
    SEMANTIC,
    MemoryFile,
    MemoryItem,
    layered_head,
    of_kind,
    recall_episodes,
)
from mini_agent.messages import system, user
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
from mini_agent.two_sessions import run_s1
from mini_agent.window import truncate_oldest

# 과제 1에서 차례로 줄여 볼 한도. 넷째 호출의 입력(전체)보다 큰 값에서 system과 질문만 남은 값보다 작은 값까지.
LIMITS = (200, 160, 120, 80, 40)
# 과제 2의 질문. 앞 둘은 지난 일을 묻는 말이 있고, 셋째는 없다.
RECALL_QUESTIONS = (
    "지난번에 내가 고양이를 몇 마리 키운다고 했지?",
    "지난번에 사는 곳 얘기했었지?",
    "그때 그 가게 이름 다시 알려 줘.",
)


def fourth_call() -> list:
    """S1 넷째 호출의 목록: system, 세 턴, 넷째 질문."""
    return [system(BASE_SYSTEM), *s1_messages(3), user(S1_TURNS[3][0])]


def exercise1() -> list[tuple[int, int, int, bool, bool]]:
    """한도를 줄이며 넷째 호출을 truncation한다: (한도, 뺀 턴 수, 자른 뒤 token, 마포구, 두 마리)."""
    counter = TokenTable()
    rows = []
    for limit in LIMITS:
        f = truncate_oldest(fourth_call(), limit, counter)
        rows.append(
            (
                limit,
                len(f.dropped),
                f.after,
                contains(f.messages, "마포구"),
                contains(f.messages, "두 마리"),
            )
        )
    print("과제 1: 한도 뺀턴 자른뒤 마포구 두마리")
    for r in rows:
        print("  " + " ".join(str(x) for x in r))
    return rows


def exercise2(items: Sequence[MemoryItem]) -> list[list[int]]:
    """질문마다 episodic에서 꺼낸 턴."""
    got = [[e.turn for e in recall_episodes(items, q)] for q in RECALL_QUESTIONS]
    print("과제 2:")
    for q, turns in zip(RECALL_QUESTIONS, got, strict=True):
        print(f"  {q} -> {turns}")
    return got


def upsert(items: Sequence[MemoryItem]) -> list[MemoryItem]:
    """episodic은 모두 두고, semantic은 ':' 앞 이름마다 마지막 하나, procedural은 같은 글자면 하나만 둔다."""
    keep: dict[tuple[str, str], MemoryItem] = {}
    episodes = []
    for item in items:
        if item.kind == EPISODIC:
            episodes.append(item)
            continue
        key = item.text.split(":")[0] if item.kind == SEMANTIC else item.text
        keep[(item.kind, key)] = item
    return [*episodes, *keep.values()]


def exercise3(path: Path) -> tuple[dict[str, int], dict[str, int], int, int]:
    """S1을 두 번 같은 파일에 적으면 semantic이 겹친다. upsert로 고치면 첫 호출이 다시 104가 된다."""
    memo = MemoryFile(path)
    run_s1(memo)
    run_s1(memo)
    raw = memo.load()
    fixed = upsert(raw)
    counts = [
        {k: len(of_kind(xs, k)) for k in (EPISODIC, SEMANTIC, PROCEDURAL)} for xs in (raw, fixed)
    ]
    tokens = []
    for xs in (raw, fixed):
        s = ChatSession(session_llm(), layered_head(xs))
        s.say(S2_TURNS[0][0])
        tokens.append(s.prompt_tokens[0])
    print(f"과제 3: 두 번 적은 파일 {counts[0]}, 첫 호출 {tokens[0]} token")
    print(f"  upsert 뒤 {counts[1]}, 첫 호출 {tokens[1]} token")
    return counts[0], counts[1], tokens[0], tokens[1]


def main() -> None:
    rows = exercise1()
    assert [(r[1], r[2]) for r in rows] == [(0, 170), (1, 133), (2, 99), (3, 45), (3, 45)]
    assert [r[3] for r in rows] == [True, False, False, False, False]
    with tempfile.TemporaryDirectory() as tmp:
        memo = MemoryFile(Path(tmp) / "one.jsonl")
        run_s1(memo)
        got = exercise2(memo.load())
        assert got == [[2], [1], []]
        raw, fixed, before, after = exercise3(Path(tmp) / "two.jsonl")
    assert raw == {EPISODIC: 8, SEMANTIC: 4, PROCEDURAL: 2}
    assert fixed == {EPISODIC: 8, SEMANTIC: 2, PROCEDURAL: 1}
    assert (before, after) == (149, 104)
    print("모두 맞다.")


if __name__ == "__main__":
    main()
