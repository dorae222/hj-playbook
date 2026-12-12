"""SciFact(초록 5,183개, 질문 300개)에서 BM25로 찾고 채점한다.

뒤 lesson(hybrid, reranker, chunking)이 이 모듈의 `bm25_run`을 1단계 검색으로 쓴다.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
from bm25 import K1, B, BM25Index, tokenize
from eval_metrics import evaluate
from scifact import Doc, Query, qrels

DEPTH = 100  # 질문마다 남기는 후보 수. recall@100까지 셀 수 있게 한다.
K1_GRID = (0.5, 0.9, 1.2, 1.5, 2.0)
B_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


def build_index(docs: Sequence[Doc], k1: float = K1, b: float = B) -> BM25Index:
    """제목 + 초록을 단어로 나눠 index를 만든다. 문서 번호는 docs의 순서다."""
    return BM25Index([tokenize(d.text) for d in docs], k1=k1, b=b)


def score_matrix(index: BM25Index, queries: Sequence[Query]) -> np.ndarray:
    """질문마다 모든 문서의 BM25 점수. shape (질문 수, 문서 수)."""
    return np.stack([index.scores(tokenize(q.text)) for q in queries])


def bm25_run(
    index: BM25Index, docs: Sequence[Doc], queries: Sequence[Query], depth: int = DEPTH
) -> dict[str, list[str]]:
    """질문 id -> 점수 상위 depth개의 문서 id(1위부터)."""
    from encoders import top_k  # 공용 top-k. sentence-transformers는 import하지 않는다.

    ids = [d.doc_id for d in docs]
    ranked = top_k(score_matrix(index, queries), ids, depth)
    return {q.query_id: r for q, r in zip(queries, ranked, strict=True)}


def grid_search(
    docs: Sequence[Doc],
    queries: Sequence[Query],
    k1s: Iterable[float] = K1_GRID,
    bs: Iterable[float] = B_GRID,
) -> list[dict[str, float]]:
    """k1과 b를 바꿔 가며 nDCG@10, recall@10, recall@100을 센다. 행 하나가 설정 하나다."""
    rows = []
    for k1 in k1s:
        for b in bs:
            index = build_index(docs, k1=k1, b=b)
            scores = evaluate(bm25_run(index, docs, queries), qrels(list(queries)))
            rows.append({"k1": k1, "b": b, **scores})
    return rows
