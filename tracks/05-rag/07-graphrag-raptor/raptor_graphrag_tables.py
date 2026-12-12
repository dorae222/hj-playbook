"""RAPTOR와 GraphRAG 논문의 표를 data/*.json에서 읽어 글이 쓰는 차이와 비율을 다시 계산한다.

- data/raptor_tables.json: RAPTOR(https://arxiv.org/abs/2401.18059 v1) Table 1·2의 tree 없이/더함과
  Table 18의 요약 노드 비율. 답을 쓰는 모델은 UnifiedQA-3B, token 예산은 400이다.
- data/graphrag_tables.json: GraphRAG(https://arxiv.org/abs/2404.16130 v2) Table 2(질문 하나에 읽는 양),
  Table 6(win rate), Table 3(답에 든 사실 문장 수).
"""

from __future__ import annotations

import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def load(name: str) -> dict:
    """data/<name>.json을 읽는다."""
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def raptor_rows() -> list[dict]:
    """데이터셋 x retriever마다 tree 없이, 더함, 차이(point). 예: QuALITY SBERT 54.9 -> 56.6, +1.7."""
    t = load("raptor_tables")["with_without"]
    rows = []
    for dataset, metric, retriever, without, with_ in t["rows"]:
        rows.append(
            {"dataset": dataset, "metric": metric, "retriever": retriever}
            | {"without": without, "with": with_, "gain": round(with_ - without, 2)}
        )
    return rows


def summary_share_rows() -> list[dict]:
    """데이터셋 x retriever마다 collapsed tree가 가져온 노드 가운데 요약 노드의 비율(%)."""
    t = load("raptor_tables")["summary_share"]
    return [
        {"dataset": ds, "retriever": r, "summary_share": t[ds][i]}
        for ds in ("NarrativeQA", "QuALITY", "QASPER")
        for i, r in enumerate(t["retrievers"])
    ]


def tokens_rows() -> list[dict]:
    """데이터셋 x 조건마다 질문 하나에 읽는 token, TS 대비 비율(%), TS가 몇 배인가.

    예: Podcast C0 26,657 token -> TS의 2.6%, TS가 38.1배.
    """
    t = load("graphrag_tables")["tokens_per_query"]
    rows = []
    for ds in ("Podcast", "News"):
        ts = t[ds]["TS"][1]
        for cond, (units, tokens) in t[ds].items():
            rows.append(
                {"dataset": ds, "condition": cond, "units": units, "tokens": tokens}
                | {"percent_of_ts": round(100 * tokens / ts, 1), "ts_times": round(ts / tokens, 1)}
            )
    return rows


def win_rate_rows() -> list[dict]:
    """기준 x 비교마다 win rate. 50이면 두 조건이 같다."""
    t = load("graphrag_tables")["win_rate"]
    return [
        {"metric": m, "pair": f"{a} vs {b}", "Podcast": p, "News": n} for m, a, b, p, n in t["rows"]
    ]


def claims_rows() -> list[dict]:
    """조건마다 답 하나의 사실 문장 수 평균."""
    t = load("graphrag_tables")["claims_per_answer"]
    return [
        {"condition": c, "Podcast": t["Podcast"][c], "News": t["News"][c]} for c in t["Podcast"]
    ]
