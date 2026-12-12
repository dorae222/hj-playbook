"""글의 예제를 한 번에 돌린다: 3월 2일 세션(S1)에서 메모리를 적고, 3월 9일 세션(S2)을 세 방식으로 연다.

세 방식은 S2의 앞부분(head)만 다르다.
- 메모리 나눔(layered): 파일에서 읽은 세 층을 규칙대로 system에 넣는다.
- S1 통째로(whole): 지난 세션의 대화 8개를 그대로 앞에 붙인다.
- 기억 없음(none): system 하나. 앞 글의 새 세션과 같다.

글의 수: 「Agent는 왜 지난 세션의 일을 모를까?」(37, 75, 113 / 45)와
「episodic, semantic, procedural 메모리는 Agent에서 각각 무엇일까?」(104/213/45, 207/251/83, 195/304/136).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from mini_agent.memory import (
    MemoryFile,
    MemoryItem,
    items_for_turn,
    layered_head,
    layers_used,
    whole_transcript_head,
)
from mini_agent.session import S1_DATE, S1_TURNS, S2_TURNS, ChatSession, s1_messages, session_llm
from mini_agent.tokens import TokenTable

STRATEGIES = ("layered", "whole", "none")


def run_s1(
    memo: MemoryFile | None = None, turns: int = len(S1_TURNS), counter: TokenTable | None = None
) -> ChatSession:
    """S1의 앞 turns턴을 돈다. memo가 있으면 턴이 끝날 때마다 메모리 항목을 파일에 적는다."""
    session = ChatSession(session_llm(counter))
    for n, (question, _) in enumerate(S1_TURNS[:turns], 1):
        reply = session.say(question)
        if memo is not None:
            memo.append(items_for_turn(n, S1_DATE, question, reply))
    return session


def run_s2(
    strategy: str, items: list[MemoryItem], counter: TokenTable | None = None
) -> ChatSession:
    """S2를 한 방식으로 돈다. 세 질문 모두 같은 응답을 받으므로 세 방식의 대화(hist)는 같다."""
    llm = session_llm(counter)
    if strategy == "layered":
        session = ChatSession(llm, layered_head(items))
    elif strategy == "whole":
        session = ChatSession(llm, whole_transcript_head(s1_messages()))
    elif strategy == "none":
        session = ChatSession(llm)
    else:
        raise ValueError(f"모르는 방식: {strategy}. {STRATEGIES} 가운데 하나")
    for question, _ in S2_TURNS:
        session.say(question)
    return session


@dataclass(frozen=True)
class S2Row:
    """S2 호출 하나의 비교 줄."""

    call: int
    question: str
    layers: list[str]
    tokens: dict[str, int]


def compare_s2(memo_path: Path, counter: TokenTable | None = None) -> list[S2Row]:
    """S1을 돌며 memo_path에 메모리를 적고, 그 파일을 읽어 S2를 세 방식으로 돈다."""
    memo = MemoryFile(memo_path)
    run_s1(memo, counter=counter)
    items = memo.load()
    runs = {s: run_s2(s, items, counter) for s in STRATEGIES}
    return [
        S2Row(i + 1, q, layers_used(items, q), {s: runs[s].prompt_tokens[i] for s in STRATEGIES})
        for i, (q, _) in enumerate(S2_TURNS)
    ]
