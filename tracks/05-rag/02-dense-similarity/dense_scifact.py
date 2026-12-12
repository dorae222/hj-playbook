"""SciFact에서 bge-small 벡터로 찾고, 거리와 압축 방식에 따라 nDCG@10이 어떻게 바뀌는지 잰다.

- 벡터: ../shared/encoders.py의 bge-small-en-v1.5(384차원). 정규화하지 않은 값을 캐시하고, 필요하면 나눈다.
- 질문에는 모델 카드가 권하는 instruction을 붙인다(BGE_QUERY_PREFIX).

줄인 것
- index 없이 문서 5,183개 전체와 점수를 낸다(exact search).
- int8 calibration에는 문서 벡터 전체를 쓴다. 실제로는 따로 떼어 둔 표본을 쓰는 편이 공정하다.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from compress import (
    dequantize_int8,
    int8_ranges,
    same_bits,
    to_bits,
    to_int8,
    to_int8_calibrated,
    truncate,
    vector_bytes,
)
from encoders import BGE_QUERY_PREFIX, encode_cached, normalize, top_k
from eval_metrics import evaluate
from scifact import Doc, Query, qrels
from similarity import score_matrix

DEPTH = 100  # recall@100까지 셀 수 있게 질문마다 남기는 후보 수
DIMS = (384, 256, 128, 64)  # 앞에서 남길 차원 수. bge-small은 Matryoshka로 학습하지 않았다.
FULL_DIM = 384


def embed_scifact(docs: Sequence[Doc], queries: Sequence[Query]) -> tuple[np.ndarray, np.ndarray]:
    """(질문 벡터 (300, 384), 문서 벡터 (5183, 384)). 정규화하지 않은 float32. 처음엔 CPU로 몇 분 걸린다."""
    d = encode_cached([doc.text for doc in docs], "bge-small-scifact-corpus")
    q = encode_cached([x.text for x in queries], "bge-small-scifact-dev", prefix=BGE_QUERY_PREFIX)
    return q, d


def run_from_scores(
    scores: np.ndarray, docs: Sequence[Doc], queries: Sequence[Query], depth: int = DEPTH
) -> dict[str, list[str]]:
    """점수 행렬 (질문 수, 문서 수) -> 질문 id별 상위 depth 문서 id."""
    ranked = top_k(scores, [d.doc_id for d in docs], depth)
    return {q.query_id: r for q, r in zip(queries, ranked, strict=True)}


def score_run(scores: np.ndarray, docs: Sequence[Doc], queries: Sequence[Query]) -> dict:
    """점수 행렬을 채점한 dict: ndcg@10, recall@10, recall@100."""
    return evaluate(run_from_scores(scores, docs, queries), qrels(list(queries)))


def metric_rows(q: np.ndarray, d: np.ndarray, docs, queries) -> list[dict]:
    """(정규화 전, 후) x (l2, ip, cosine) 여섯 행. 정규화한 뒤에는 세 값이 같아야 한다."""
    rows = []
    for normed in (False, True):
        qq, dd = (normalize(q), normalize(d)) if normed else (q, d)
        for metric in ("l2", "ip", "cosine"):
            s = score_run(score_matrix(metric, qq, dd), docs, queries)
            rows.append({"vectors": "unit" if normed else "raw", "metric": metric, **s})
    return rows


def compress_rows(q: np.ndarray, d: np.ndarray, docs, queries) -> list[dict]:
    """같은 벡터를 자르고 양자화한 방식마다 nDCG@10 등과 벡터 하나의 byte."""
    qn, dn = normalize(q), normalize(d)
    int8_bytes = vector_bytes(FULL_DIM, "int8")
    scored: list[tuple[str, float, np.ndarray]] = []
    for dim in DIMS:  # 앞 차원 자르기. cosine이므로 다시 정규화할 필요가 없다.
        s = score_matrix("cosine", truncate(qn, dim), truncate(dn, dim))
        scored.append((f"float32 {dim}", vector_bytes(dim, "float32"), s))
    q8, d8 = to_int8(qn).astype(np.float32), to_int8(dn).astype(np.float32)
    scored.append(("int8 x127", int8_bytes, score_matrix("cosine", q8, d8)))
    lo, step = int8_ranges(dn)  # 문서 벡터로 차원마다 범위를 정한다
    qc, dc = to_int8_calibrated(qn, lo, step), to_int8_calibrated(dn, lo, step)
    codes = qc.astype(np.float32) @ dc.astype(np.float32).T  # 칸 번호끼리 바로 내적(잘못된 쓰기)
    scored.append(("int8 calibrated, codes ip", int8_bytes, codes))
    deq = score_matrix("cosine", qn, dequantize_int8(dc, lo, step))  # 질문은 float32 그대로
    scored.append(("int8 calibrated, dequantized", int8_bytes, deq))
    bits = same_bits(to_bits(qn), to_bits(dn)).astype(np.float32)
    scored.append(("binary", vector_bytes(FULL_DIM, "binary"), bits))
    return [{"method": m, "bytes": b, **score_run(s, docs, queries)} for m, b, s in scored]


def norm_stats(x: np.ndarray) -> dict[str, float]:
    """벡터 길이(L2 norm)의 최솟값, 평균, 최댓값."""
    n = np.linalg.norm(x, axis=1)
    return {"min": float(n.min()), "mean": float(n.mean()), "max": float(n.max())}
