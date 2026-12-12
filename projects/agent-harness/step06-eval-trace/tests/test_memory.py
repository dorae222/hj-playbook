"""CoALA의 세 층. 「episodic, semantic, procedural 메모리는 Agent에서 각각 무엇일까?」의 표를 지킨다."""

from __future__ import annotations

from pathlib import Path

import pytest

from mini_agent.memory import (
    EPISODIC,
    PROCEDURAL,
    SEMANTIC,
    MemoryFile,
    MemoryItem,
    item_tokens,
    layered_head,
    layers_used,
    of_kind,
    recall_episodes,
    system_text,
)
from mini_agent.session import S2_TURNS
from mini_agent.tokens import TokenTable
from mini_agent.two_sessions import compare_s2, run_s1, run_s2

POST_SYSTEM = """너는 사용자를 돕는 비서다.

[일하는 방법]
- 가게나 상품을 추천할 때는 두 곳까지만 알려 준다.

[사용자에 대해 알고 있는 것]
- 사는 곳: 서울 마포구
- 반려동물: 고양이 두 마리"""


@pytest.fixture
def items(tmp_path: Path) -> list[MemoryItem]:
    memo = MemoryFile(tmp_path / "memo.jsonl")
    run_s1(memo)
    return memo.load()


def test_layers_grow_at_different_rates(items: list[MemoryItem]) -> None:
    counter = TokenTable()
    expected = {
        EPISODIC: ([1, 2, 3, 4], [38, 36, 57, 44], 175),
        SEMANTIC: ([1, 2], [8, 11], 19),
        PROCEDURAL: ([4], [20], 20),
    }
    for kind, (turns, tokens, total) in expected.items():
        xs = of_kind(items, kind)
        assert [i.turn for i in xs] == turns, f"글: {kind}가 적힌 턴"
        assert item_tokens(xs, counter) == tokens, f"글: {kind} 항목마다의 token"
        assert sum(tokens) == total, f"글: {kind} 합"


def test_file_survives_session(tmp_path: Path) -> None:
    path = tmp_path / "memo.jsonl"
    assert MemoryFile(path).load() == [], "파일이 없으면 첫 세션이라 빈 메모리"
    run_s1(MemoryFile(path))
    again = MemoryFile(path).load()
    assert len(again) == 7, "S1이 끝나면 항목 7개(4 + 2 + 1)가 파일에 남는다"
    assert again[0] == MemoryItem(EPISODIC, 1, "3월 2일", again[0].text), (
        "읽은 항목은 적은 항목과 같은 값"
    )
    assert path.read_text(encoding="utf-8").count("\n") == 7, "JSON Lines: 한 줄에 항목 하나"


def test_first_call_system_matches_post(items: list[MemoryItem]) -> None:
    head = layered_head(items)(S2_TURNS[0][0])
    assert head[0].content == system_text(items) == POST_SYSTEM, "글에 실린 첫 호출의 system 메시지"


def test_recall_only_on_past_question(items: list[MemoryItem]) -> None:
    assert recall_episodes(items, S2_TURNS[0][0]) == [], (
        "지난 일을 묻지 않으면 episodic을 넣지 않는다"
    )
    got = recall_episodes(items, S2_TURNS[1][0])
    assert [e.turn for e in got] == [3], "'지난번에 추천해 준' 질문에는 추천한 셋째 턴의 기록 하나"
    assert "망원동" in got[0].text, "찾은 기록에 가게가 있다"


def test_s2_table(tmp_path: Path) -> None:
    rows = compare_s2(tmp_path / "memo.jsonl")
    tokens = [(r.tokens["layered"], r.tokens["whole"], r.tokens["none"]) for r in rows]
    assert tokens == [(104, 213, 45), (207, 251, 83), (195, 304, 136)], "글의 S2 세 호출 표"
    assert [r.layers for r in rows] == [
        [PROCEDURAL, SEMANTIC],
        [PROCEDURAL, SEMANTIC, f"{EPISODIC} [3]"],
        [PROCEDURAL, SEMANTIC],
    ], "글의 '꺼낸 메모리' 칸"


def test_layer_inclusion_rate(tmp_path: Path) -> None:
    rows = compare_s2(tmp_path / "memo.jsonl")
    used = [" ".join(r.layers) for r in rows]
    counts = {k: sum(k in u for u in used) for k in (PROCEDURAL, SEMANTIC, EPISODIC)}
    assert counts == {PROCEDURAL: 3, SEMANTIC: 3, EPISODIC: 1}, (
        "procedural과 semantic은 매번, episodic은 한 번"
    )


def test_first_call_saving(tmp_path: Path) -> None:
    row = compare_s2(tmp_path / "memo.jsonl")[0]
    t = row.tokens
    assert t["layered"] - t["none"] == 59, "나눠 둔 메모리가 첫 호출에 더한 token"
    assert t["whole"] - t["none"] == 168, "통째로 붙인 대화가 첫 호출에 더한 token"
    assert t["layered"] * 2 < t["whole"], "글: 104는 213의 절반이 안 된다"


def test_unknown_strategy_rejected(items: list[MemoryItem]) -> None:
    with pytest.raises(ValueError, match="모르는 방식"):
        run_s2("all", items)


def test_layers_used_without_memory() -> None:
    assert layers_used([], S2_TURNS[1][0]) == [], "메모리가 비면 아무 층도 넣지 않는다"
