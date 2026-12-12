"""두 검색기의 결과를 한 목록으로 합친다: RRF(순위만 더함)와 min-max 가중 합(점수를 맞춰 섞음).

식
- RRF: score(d) = sum_{r in R} 1 / (k + r(d)), 순위 r은 1부터, k = 60.
  Cormack, Clarke, Büttcher, "Reciprocal Rank Fusion outperforms Condorcet and individual Rank
  Learning Methods", SIGIR 2009: https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf
- min-max: (s - min) / (max - min). 1위가 1, 꼴찌가 0이 된다.
- 가중 합: alpha * dense + (1 - alpha) * bm25. alpha는 dense 쪽 몫이다(alpha = 1이면 dense만).

구현 참고
- Elasticsearch RRF retriever: `rank_constant` 기본값 60, 한 목록에 없는 문서는 그 목록의 항을 더하지 않는다.
  https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion
- Qdrant: k 기본값 2, 순위를 0부터 센다. 1부터 세는 k = 1과 같은 식이다.
  https://qdrant.tech/documentation/search/hybrid-queries/

줄인 것
- 점수가 같은 문서는 먼저 적힌 쪽을 앞에 둔다. 엔진마다 동점 규칙이 다르다.
- min-max의 최솟값과 최댓값은 넘겨받은 점수 전체에서 구한다.
  # 실제: 엔진은 각 검색기가 돌려준 상위 후보 안에서만 맞춘다. 후보가 바뀌면 0과 1의 기준도 바뀐다.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

RRF_K = 60  # 논문이 예비 실험에서 고른 값. Elasticsearch의 rank_constant 기본값과 같다.
EPS = 1e-12  # 점수가 모두 같을 때 0으로 나누지 않게


def rrf_scores(rankings: Sequence[Mapping[str, int]], k: float = RRF_K) -> dict[str, float]:
    """순위 목록 여러 개를 RRF 점수로 합친다.

    rankings: 목록마다 {문서: 순위(1부터)}. 어떤 목록에 없는 문서는 그 목록의 항을 더하지 않는다.
    예(글의 예제): D1이 BM25 1위, Dense 2위면 1/61 + 1/62 = 0.0325
    """
    out: dict[str, float] = {}
    for ranking in rankings:
        for doc, r in ranking.items():
            out[doc] = out.get(doc, 0.0) + 1.0 / (k + r)
    return out


def rrf_contribution(rank: int, k: float = RRF_K) -> float:
    """순위 하나가 RRF 점수에 보태는 값 1 / (k + rank). k가 클수록 순위끼리의 차이가 눌린다."""
    return 1.0 / (k + rank)


def order_by(scores: Mapping[str, float]) -> list[str]:
    """점수가 큰 순서의 문서 목록. 같으면 dict에 먼저 적힌 문서가 앞이다(sorted는 stable)."""
    return sorted(scores, key=lambda d: -scores[d])


def ranks_from_order(order: Sequence[str]) -> dict[str, int]:
    """1위부터 늘어놓은 문서 목록 -> {문서: 순위(1부터)}."""
    return {d: i for i, d in enumerate(order, start=1)}


def fuse_runs_rrf(
    runs: Sequence[Mapping[str, Sequence[str]]], k: float = RRF_K, depth: int | None = None
) -> dict[str, list[str]]:
    """질문별 순위 목록(run) 여러 개를 RRF로 합친 run.

    runs: run마다 질문 id -> 1위부터의 문서 id 목록. 질문 id는 첫 run의 것을 쓴다.
    depth: 합친 목록에서 남길 개수. None이면 모두 남긴다.
    """
    fused = {}
    for qid in runs[0]:
        scores = rrf_scores([ranks_from_order(run.get(qid, [])) for run in runs], k)
        fused[qid] = order_by(scores)[:depth]
    return fused


def minmax(scores: np.ndarray, axis: int = -1) -> np.ndarray:
    """axis 방향으로 (s - min) / (max - min). 1차원이면 목록 하나, 2차원이면 질문(행)마다 맞춘다.

    불변식: 결과는 0 이상 1 이하이고, 최댓값 자리는 1, 최솟값 자리는 0이다.
    """
    lo = scores.min(axis=axis, keepdims=True)
    hi = scores.max(axis=axis, keepdims=True)
    return (scores - lo) / np.maximum(hi - lo, EPS)


def weighted_sum(dense: np.ndarray, sparse: np.ndarray, alpha: float) -> np.ndarray:
    """min-max로 맞춘 두 점수를 alpha : (1 - alpha)로 섞는다. 두 배열의 shape가 같아야 한다."""
    return alpha * minmax(dense) + (1 - alpha) * minmax(sparse)


def crossover_alpha(dense_a: float, sparse_a: float, dense_b: float, sparse_b: float) -> float:
    """문서 a, b의 섞은 점수가 같아지는 alpha. 입력은 min-max로 맞춘 값이다.

    alpha * da + (1 - alpha) * sa = alpha * db + (1 - alpha) * sb 를 alpha로 푼 값.
    예(글의 예제): D1(dense 0.714, bm25 1.000)과 D4(1.000, 0.145) -> 0.7496
    """
    gap_sparse = sparse_a - sparse_b
    gap_dense = dense_b - dense_a
    return gap_sparse / (gap_sparse + gap_dense)
