"""두 논문 표의 숫자: RAPTOR Table 1·2·18, GraphRAG Table 2·3·6."""

from __future__ import annotations

import raptor_graphrag_tables as pt


def gains(retriever: str) -> dict[str, float]:
    return {r["dataset"]: r["gain"] for r in pt.raptor_rows() if r["retriever"] == retriever}


def test_raptor_sbert_rows() -> None:
    # 글 표(SBERT): NarrativeQA METEOR 18.15 -> 19.20, QuALITY 54.9 -> 56.6, QASPER 36.23 -> 36.70
    rows = {
        r["dataset"]: (r["without"], r["with"])
        for r in pt.raptor_rows()
        if r["retriever"] == "SBERT"
    }
    assert rows == {
        "NarrativeQA": (18.15, 19.20),
        "QuALITY": (54.9, 56.6),
        "QASPER": (36.23, 36.70),
    }


def test_raptor_gains() -> None:
    # 글: 차이는 0.47에서 1.7 point. BM25일 때 NarrativeQA METEOR가 13.98에서 17.03으로(3.05) 더 크게
    g = gains("SBERT")
    assert (min(g.values()), max(g.values())) == (0.47, 1.7)
    assert gains("BM25")["NarrativeQA"] == 3.05
    assert all(r["gain"] > 0 for r in pt.raptor_rows())  # 아홉 행 모두 tree를 더한 쪽이 높다


def test_summary_share() -> None:
    # 글: 데이터셋과 retriever에 따라 18.5%에서 57%, NarrativeQA·DPR이 57.4%로 가장 높고 QASPER·SBERT가 18.5%
    rows = pt.summary_share_rows()
    hi = max(rows, key=lambda r: r["summary_share"])
    lo = min(rows, key=lambda r: r["summary_share"])
    assert (hi["dataset"], hi["retriever"], round(hi["summary_share"], 1)) == (
        "NarrativeQA",
        "DPR",
        57.4,
    )
    assert (lo["dataset"], lo["retriever"], round(lo["summary_share"], 1)) == (
        "QASPER",
        "SBERT",
        18.5,
    )


def tokens(dataset: str, cond: str) -> dict:
    return next(r for r in pt.tokens_rows() if r["dataset"] == dataset and r["condition"] == cond)


def test_graphrag_tokens() -> None:
    # 글: Podcast C0 단위 34 token 26,657 TS 대비 2.6% TS가 38.1배 / News C0 2.3% 42.9배
    p, n = tokens("Podcast", "C0"), tokens("News", "C0")
    assert (p["units"], p["tokens"], p["percent_of_ts"], p["ts_times"]) == (34, 26_657, 2.6, 38.1)
    assert (n["percent_of_ts"], n["ts_times"]) == (2.3, 42.9)
    # 글: Podcast C3 73.5% 1.4배, News C3 66.8% 1.5배
    assert (tokens("Podcast", "C3")["percent_of_ts"], tokens("Podcast", "C3")["ts_times"]) == (
        73.5,
        1.4,
    )
    assert (tokens("News", "C3")["percent_of_ts"], tokens("News", "C3")["ts_times"]) == (66.8, 1.5)


def test_graphrag_win_rates() -> None:
    # 글: Comprehensiveness C0 대 TS 50.24, C0 대 SS 71.92, TS 대 SS 83.12(Podcast),
    #     Directness C0 대 SS 35.12, Empowerment C0 대 SS 42.96
    w = {(r["metric"], r["pair"]): r["Podcast"] for r in pt.win_rate_rows()}
    assert w[("Comprehensiveness", "C0 vs TS")] == 50.24
    assert w[("Comprehensiveness", "C0 vs SS")] == 71.92
    assert w[("Comprehensiveness", "TS vs SS")] == 83.12
    assert w[("Directness", "C0 vs SS")] == 35.12
    assert w[("Empowerment", "C0 vs SS")] == 42.96


def test_graphrag_claims() -> None:
    # 글: Podcast에서 C0의 답에는 사실 문장이 평균 32.21개, vector RAG의 답에는 26.50개(Table 3)
    c = {r["condition"]: r["Podcast"] for r in pt.claims_rows()}
    assert (c["C0"], c["SS"]) == (32.21, 26.50)
    assert min(c, key=c.get) == "SS"  # 모든 조건이 SS보다 사실 문장이 많다
