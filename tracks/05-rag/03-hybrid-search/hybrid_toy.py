"""짝 글의 예제: 문서 5개, 쿼리 "고양이 사료 추천" 하나, 손으로 정한 4차원 벡터와 관련도.

문서 내용은 문장이 아니라 여섯 단어의 빈도로만 정했다(TF 표). BM25와 TF-IDF는 01-bm25의 BM25Index로
세고, Dense 점수는 손으로 정한 벡터의 내적이다. 모델에서 나온 벡터가 아니다.

줄인 것
- 관련도(0~3)는 글쓴이가 정한 값이다. 이 예제로 어느 방식이 낫다고 말할 수는 없다.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
from bm25 import BM25Index, rank_of, tfidf_scores
from eval_metrics import ndcg_at_k
from hybrid import minmax, order_by, rrf_scores

VOCAB = ("고양이", "사료", "추천", "강아지", "간식", "건강")
QUERY = ("고양이", "사료", "추천")
# 문서마다 VOCAB 여섯 단어의 빈도
TF = {
    "D1": (1, 1, 1, 0, 0, 0),
    "D2": (3, 3, 0, 2, 2, 2),
    "D3": (0, 1, 1, 2, 0, 0),
    "D4": (1, 0, 0, 0, 1, 2),
    "D5": (0, 1, 0, 1, 1, 0),
}
DOCS = tuple(TF)
# 손으로 정한 4차원 벡터. D4를 쿼리와 비슷한 방향에 두었다.
DOC_VEC = np.array(
    [
        [0.9, 0.1, 0.3, 0.1],  # D1
        [0.5, 0.5, 0.6, 0.2],  # D2
        [0.2, 0.8, 0.1, 0.4],  # D3
        [0.8, 0.3, 0.1, 0.5],  # D4
        [0.1, 0.2, 0.9, 0.3],  # D5
    ]
)
Q_VEC = np.array([0.8, 0.2, 0.0, 0.6])
REL = {"D1": 3, "D2": 1, "D3": 0, "D4": 2, "D5": 0}  # 관련도 0~3
CUTOFF = 3  # nDCG@3, Recall@3
TOY_ALPHA = 0.7  # 글이 섞은 점수를 보인 alpha. 임의로 정한 값이다.


def doc_words(doc: str) -> list[str]:
    """빈도 표의 한 행을 단어 나열로 편다. 예: D4 -> [고양이, 간식, 건강, 건강]."""
    return [w for w, n in zip(VOCAB, TF[doc], strict=True) for _ in range(n)]


def toy_index(k1: float = 1.2, b: float = 0.75) -> BM25Index:
    """다섯 문서의 BM25 index. avgdl = 26 / 5 = 5.2."""
    return BM25Index([doc_words(d) for d in DOCS], k1=k1, b=b)


def as_dict(values: Sequence[float]) -> dict[str, float]:
    """문서 순서대로의 값 배열 -> {문서: 값}."""
    return {d: float(v) for d, v in zip(DOCS, values, strict=True)}


def bm25(k1: float = 1.2, b: float = 0.75) -> dict[str, float]:
    return as_dict(toy_index(k1, b).scores(QUERY))


def tfidf() -> dict[str, float]:
    return as_dict(tfidf_scores(toy_index(), QUERY))


def dense_dot(q: np.ndarray = Q_VEC) -> dict[str, float]:
    """쿼리 벡터 q(4,)와 문서 벡터의 내적. 글은 순위와 가중 합에 코사인이 아닌 내적을 쓴다."""
    return as_dict(DOC_VEC @ q)


def dense_cosine() -> dict[str, float]:
    norms = np.linalg.norm(DOC_VEC, axis=1) * np.linalg.norm(Q_VEC)
    return as_dict(DOC_VEC @ Q_VEC / norms)


def ranks(scores: Mapping[str, float]) -> dict[str, int]:
    """{문서: 점수} -> {문서: 순위}. 동점이면 위에 적힌 문서가 앞이다."""
    return rank_of([scores[d] for d in DOCS], DOCS)


def weighted(alpha: float, q: np.ndarray = Q_VEC) -> dict[str, float]:
    """글의 가중 합: min-max로 맞춘 내적과 BM25를 alpha : (1 - alpha)로 섞는다."""
    n_dense = minmax(np.array(list(dense_dot(q).values())))
    n_bm25 = minmax(np.array(list(bm25().values())))
    return as_dict(alpha * n_dense + (1 - alpha) * n_bm25)


def orders(q: np.ndarray = Q_VEC, alpha: float = TOY_ALPHA) -> dict[str, list[str]]:
    """다섯 방식(TF-IDF, BM25, Dense, RRF, 가중 합)의 1위부터의 순서."""
    sparse, dense = bm25(), dense_dot(q)
    fused = rrf_scores([ranks(sparse), ranks(dense)])
    scores = {
        "TF-IDF": tfidf(),
        "BM25": sparse,
        "Dense": dense,
        "RRF": {d: fused[d] for d in DOCS},  # 동점이면 위에 적힌 문서가 앞이도록 순서를 맞춘다
        "가중 합": weighted(alpha, q),
    }
    return {name: order_by(s) for name, s in scores.items()}


def recall(order: Sequence[str], k: int = CUTOFF, rel: Mapping[str, int] = REL) -> float:
    """관련도가 0보다 큰 문서 가운데 상위 k개에 든 비율."""
    relevant = {d for d, g in rel.items() if g > 0}
    return len(relevant & set(order[:k])) / len(relevant)


def ndcg(order: Sequence[str], k: int = CUTOFF, rel: Mapping[str, int] = REL) -> float:
    return ndcg_at_k(order, rel, k)


def rerank_oracle(order: Sequence[str], n: int) -> list[str]:
    """상위 n개만 관련도 순으로 다시 놓고 나머지는 그대로 둔다. 완벽한 reranker의 흉내다."""
    head = sorted(order[:n], key=lambda d: -REL[d])
    return head + list(order[n:])


def rerank_with(order: Sequence[str], n: int, score: Callable[[str], float]) -> list[str]:
    """상위 n개만 score가 큰 순서로 다시 놓는다. 실제 reranker 점수를 넣을 때 쓴다."""
    head = sorted(order[:n], key=lambda d: -score(d))
    return head + list(order[n:])
