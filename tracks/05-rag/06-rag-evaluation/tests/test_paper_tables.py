"""두 논문 표의 숫자: ARES Table 1 평균 차이, Self-RAG Figure 3(a)."""

from __future__ import annotations

import paper_tables as pt


def test_ares_context_relevance() -> None:
    # 글: Context Relevance 평균으로 ARES가 RAGAS보다 59.9%p 높다
    m = pt.ares_means("context_relevance")
    assert round(m["ARES"] - m["RAGAS"], 1) == 59.9
    assert (round(m["RAGAS"], 2), round(m["GPT-3.5 judge"], 2), round(m["ARES"], 2)) == (
        23.30,
        74.53,
        83.22,
    )


def test_ares_answer_relevance() -> None:
    # 글: Answer Relevance에서는 RAGAS와의 차이가 14.4%p(14.35를 소수 첫째 자리로 올림)
    m = pt.ares_means("answer_relevance")
    assert round(m["ARES"] - m["RAGAS"], 2) == 14.35


def test_ares_record() -> None:
    # 글의 표: ReCoRD Context Relevance는 ARES 67.8% < GPT-3.5 judge 81.0%
    row = next(
        r for r in pt.ares_rows() if r["axis"] == "context_relevance" and r["dataset"] == "ReCoRD"
    )
    assert (row["ARES"], row["GPT-3.5 judge"]) == (67.8, 81.0)


def test_selfrag_ablation() -> None:
    # 글의 표: PopQA 45.5, 41.8, 28.3, 24.7. PubHealth는 72.6~73.5
    rows = pt.selfrag_rows()
    assert [r["PopQA"] for r in rows] == [45.5, 41.8, 28.3, 24.7]
    pub = [r["PubHealth"] for r in rows]
    assert (min(pub), max(pub)) == (72.6, 73.5)
