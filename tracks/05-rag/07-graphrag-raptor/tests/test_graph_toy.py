"""GraphRAG 글의 예제 숫자: knowledge graph, community, token, map-reduce, win rate.

embedding이 필요한 vector RAG 쪽은 test_graphrag_vector.py가 results/*.csv로 확인한다.
"""

from __future__ import annotations

import graph_toy as gt
import pytest


@pytest.fixture(scope="module")
def weights() -> dict:
    return gt.edge_weights()


@pytest.fixture(scope="module")
def part(weights: dict) -> dict[str, str]:
    return gt.leiden(weights)


def test_graph_size(weights: dict, part: dict[str, str]) -> None:
    # 글: chunk 8개에서 entity 13개와 relationship 14개, Halden Bridge와 Mira Ost의 weight는 2
    assert len(part) == 13
    assert len(weights) == 14
    assert weights[("Halden Bridge", "Mira Ost")] == 2


def test_communities(part: dict[str, str]) -> None:
    # 글: microsoft/graphrag와 같은 Leiden 함수와 기본 설정으로 나누면 community 3개
    members = {c: sorted(n for n, p in part.items() if p == c) for c in set(part.values())}
    assert members["A"] == [
        "City Council",
        "Halden Bridge",
        "Lumen River",
        "Mira Ost",
        "Repair Budget",
    ]
    assert members["C"] == ["Inspectors", "Steel Cables"]
    assert len(members["B"]) == 6


def test_modularity(weights: dict, part: dict[str, str]) -> None:
    # README: 나눈 결과의 modularity 0.494
    assert round(gt.modularity(weights, part), 3) == 0.494


def test_chunk_cover(part: dict[str, str]) -> None:
    # 노트북: c3은 A와 B 양쪽에, c7·c8은 A와 C 양쪽에 정보를 준다
    cover = gt.chunk_cover(part)
    assert (cover["c3"], cover["c7"], cover["c8"]) == ("AB", "AC", "AC")


def test_token_counts() -> None:
    # 글: community 요약별 token A 30, B 31, C 20 합 81. 요약 81 token이 원문 chunk 152 token의 53%
    s = gt.count_tokens(gt.SUMMARIES)
    c = gt.count_tokens(gt.CHUNKS)
    assert s == {"A": 30, "B": 31, "C": 20}
    assert sum(c.values()) == 152
    assert round(100 * sum(s.values()) / sum(c.values())) == 53


def test_map_reduce() -> None:
    # 글: A 75, B 80, C 60 -> reduce에 넣는 순서 B > A > C / A 10, B 95, C 0 -> 0점 버림 -> B > A
    assert gt.map_reduce_order(gt.HELPFULNESS[gt.GLOBAL_Q]) == ["B", "A", "C"]
    assert gt.map_reduce_order(gt.HELPFULNESS[gt.LOCAL_Q]) == ["B", "A"]


def test_win_rate() -> None:
    # 글: 여섯 번 이기고 두 번 비기고 두 번 지면 win rate는 70. 50이면 두 방법이 같다
    assert gt.win_rate(6, 2, 2) == 70
    assert gt.win_rate(0, 10, 0) == 50


def test_fill_window_stops_at_first_overflow() -> None:
    # 글: context window 40 token에 c2, c3 (40 token). 다음 c8(23 token)은 넘치므로 멈춘다
    tokens = gt.count_tokens(gt.CHUNKS)
    w = gt.fill_window(["c2", "c3", "c8", "c1"], tokens, 40)
    assert (w.chunks, w.tokens, w.themes) == (("c2", "c3"), 40, ("design",))
