"""Self-RAG 글의 숫자: 검색 비율과 threshold, 후보 셋의 critique 점수."""

from __future__ import annotations

import pytest
import selfrag_toy as sr


def test_retrieve_decision() -> None:
    # 글의 출력: q1 비율 0.70 -> 검색, q0 비율 0.10 -> 검색 안 함(delta 0.2)
    (q1, p1), (q0, p0) = sr.RETRIEVE_PROBS.items()
    assert q1.startswith("q1") and q0.startswith("q0")
    assert round(sr.retrieve_ratio(*p1), 2) == 0.70 and sr.should_retrieve(*p1)
    assert round(sr.retrieve_ratio(*p0), 2) == 0.10 and not sr.should_retrieve(*p0)


def test_delta_boundary() -> None:
    # 글: delta가 0.70에 이르면 다리 질문도 검색하지 않는다
    p1 = sr.RETRIEVE_PROBS["q1 Who designed the Lumen Bridge?"]
    assert sr.should_retrieve(*p1, delta=0.69)
    assert not sr.should_retrieve(*p1, delta=0.70)


@pytest.mark.parametrize(
    ("name", "rel", "sup", "use", "score"),
    [
        # 글의 출력: y1 0.30 0.20 +0.350 -> 1.295
        ("y1", 0.30, 0.20, 0.350, 1.295),
        # 글의 출력: y2 0.95 0.90 +0.825 -> 2.812(2.8125를 셋째 자리로)
        ("y2", 0.95, 0.90, 0.825, 2.8125),
        # 글의 출력: y3 0.80 0.70 -0.450 -> 1.675
        ("y3", 0.80, 0.70, -0.450, 1.675),
    ],
)
def test_critique_scores(name: str, rel: float, sup: float, use: float, score: float) -> None:
    c = next(x for x in sr.CANDIDATES if x.name == name)
    s = sr.critique(c)
    assert (round(s["IsRel"], 3), round(s["IsSup"], 3), round(s["IsUse"], 3)) == (rel, sup, use)
    assert round(sr.segment_score(c), 4) == score


def test_pick() -> None:
    # 글의 출력: p(y)만 보면 y1, 검색 1순위 문서만 쓰면 y1, Self-RAG 점수로 y2
    assert max(sr.CANDIDATES, key=lambda c: c.p_segment).name == "y1"
    assert sr.CANDIDATES[0].name == "y1"
    assert sr.pick() == "y2"
    # critique weight를 모두 0으로 두면 p(y)만 남아 y1을 고른다
    assert sr.pick(weights={"IsRel": 0.0, "IsSup": 0.0, "IsUse": 0.0}) == "y1"


def test_defaults() -> None:
    # 글: delta 0.2, weight IsRel 1.0, IsSup 1.0, IsUse 0.5
    assert sr.DELTA == 0.2
    assert sr.WEIGHTS == {"IsRel": 1.0, "IsSup": 1.0, "IsUse": 0.5}
