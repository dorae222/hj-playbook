"""검색 순위를 채점하는 지표: recall@k, MRR@k, nDCG@k.

참고
- nDCG: Järvelin & Kekäläinen, "Cumulated gain-based evaluation of IR techniques", TOIS 2002.
  할인은 1 / log2(순위 + 1), 이득은 관련도를 그대로 쓴다(지수 2^rel - 1을 쓰지 않는 꼴).
- BEIR가 쓰는 pytrec_eval도 nDCG의 이득을 관련도 그대로 쓴다:
  https://github.com/beir-cellar/beir/blob/ef83d29307061c65d04b035b4f4e7c18bd8374af/beir/retrieval/evaluation.py

줄인 것
- 순위가 같은 문서를 처리하는 규칙은 두지 않는다. run에 적힌 순서를 그대로 순위로 본다.
- 관련도는 dict(문서 -> 정수 관련도) 또는 set(관련 문서, 관련도 1)로 받는다.

자료형
- run: 질문 id -> 1위부터 늘어놓은 문서 id 목록
- qrels: 질문 id -> 관련 문서 set 또는 {문서: 관련도}
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

Relevance = Mapping[str, int] | set[str] | frozenset[str]


def _grades(rel: Relevance) -> dict[str, int]:
    """set이면 관련도 1로, dict면 그대로. 관련도 0인 문서는 뺀다."""
    if isinstance(rel, Mapping):
        return {d: int(g) for d, g in rel.items() if g > 0}
    return dict.fromkeys(rel, 1)


def recall_at_k(ranked: Sequence[str], rel: Relevance, k: int) -> float:
    """상위 k개 안에 든 관련 문서 수 / 관련 문서 수. 관련 문서가 없으면 0.

    예: 관련 {D1, D2, D4}, 순서 D2 D1 D3 -> recall@3 = 2/3
    """
    grades = _grades(rel)
    if not grades:
        return 0.0
    return sum(d in grades for d in ranked[:k]) / len(grades)


def mrr_at_k(ranked: Sequence[str], rel: Relevance, k: int) -> float:
    """처음 나온 관련 문서의 순위 r에 대해 1 / r. 상위 k개 안에 없으면 0."""
    grades = _grades(rel)
    for i, d in enumerate(ranked[:k], start=1):
        if d in grades:
            return 1.0 / i
    return 0.0


def dcg(gains: Sequence[float]) -> float:
    """1위부터의 이득 목록으로 DCG를 센다. i위의 할인은 1 / log2(i + 1)."""
    return sum(g / math.log2(i + 1) for i, g in enumerate(gains, start=1))


def ndcg_at_k(ranked: Sequence[str], rel: Relevance, k: int) -> float:
    """DCG@k / IDCG@k. IDCG는 관련도를 큰 순서로 놓았을 때의 DCG다.

    예(하이브리드 글의 관련도 D1 3, D2 1, D4 2): IDCG@3 = 3 + 2/log2(3) + 1/2 = 4.7619
    """
    grades = _grades(rel)
    ideal = dcg(sorted(grades.values(), reverse=True)[:k])
    if ideal == 0:
        return 0.0
    return dcg([grades.get(d, 0) for d in ranked[:k]]) / ideal


METRICS = {"recall": recall_at_k, "mrr": mrr_at_k, "ndcg": ndcg_at_k}


def per_query(
    run: Mapping[str, Sequence[str]], qrels: Mapping[str, Relevance], metric: str, k: int
) -> dict[str, float]:
    """질문마다 지표 값. run에 없는 질문은 빈 순위(0점)로 센다."""
    fn = METRICS[metric]
    return {q: fn(run.get(q, []), rel, k) for q, rel in qrels.items()}


def evaluate(
    run: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Relevance],
    cutoffs: Sequence[tuple[str, int]] = (("ndcg", 10), ("recall", 10), ("recall", 100)),
) -> dict[str, float]:
    """여러 지표의 질문 평균. 열 이름은 "ndcg@10"처럼 붙는다."""
    out = {}
    for metric, k in cutoffs:
        vals = per_query(run, qrels, metric, k)
        out[f"{metric}@{k}"] = sum(vals.values()) / len(vals)
    return out
