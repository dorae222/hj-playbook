"""GraphRAG 글의 vector RAG 숫자(all-mpnet-base-v2). results/graphrag_*.csv가 없으면 건너뛴다."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read(name: str) -> list[dict]:
    path = RESULTS / name
    if not path.exists():
        pytest.skip(f"{name}이 없다. run.py graphrag를 먼저 돌린다")
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ranked(query: str) -> list[tuple[str, float]]:
    rows = [r for r in read("graphrag_vector.csv") if r["query"] == query]
    return [(r["chunk"], round(float(r["cosine"]), 3)) for r in rows]


def test_global_query_order() -> None:
    # 글: c2 0.296, c3 0.261, c8 0.261, c1 0.256, c7 0.238, c5 0.203, c4 0.197, c6 0.152
    assert ranked("global") == [
        ("c2", 0.296),
        ("c3", 0.261),
        ("c8", 0.261),
        ("c1", 0.256),
        ("c7", 0.238),
        ("c5", 0.203),
        ("c4", 0.197),
        ("c6", 0.152),
    ]


def test_local_query_order() -> None:
    # 글: c1 0.687, c2 0.624, c7 0.512, c3 0.451, c4 0.434, c6 0.394, c5 0.390, c8 0.365
    assert ranked("local") == [
        ("c1", 0.687),
        ("c2", 0.624),
        ("c7", 0.512),
        ("c3", 0.451),
        ("c4", 0.434),
        ("c6", 0.394),
        ("c5", 0.390),
        ("c8", 0.365),
    ]


def window(size: int) -> dict:
    return next(r for r in read("graphrag_window.csv") if int(r["window"]) == size)


def test_window_40() -> None:
    # 글: context window 40 token에 넣은 chunk: c2, c3 (40 token), 넣은 chunk의 주제: 설계 (1/3)
    w = window(40)
    assert (w["chunks"], int(w["tokens"]), int(w["n_themes"])) == ("c2 c3", 40, 1)


def test_window_100() -> None:
    # 글: context window를 100 token으로 늘려도 chunk 4개(81 token)를 넣고, 주제는 두 가지만 담는다
    w = window(100)
    assert (len(w["chunks"].split()), int(w["tokens"]), int(w["n_themes"])) == (4, 81, 2)


def test_all_themes_need_whole_corpus() -> None:
    # README: 세 주제를 모두 담으려면 window가 원문 전체(152 token)만큼 커야 한다
    assert [int(window(s)["n_themes"]) for s in (120, 152)] == [2, 3]
