"""질문 벡터와 문서 벡터의 가까움 세 가지: L2 거리, 내적, cosine 유사도.

식
- L2 거리 ||q - d||: 작을수록 가깝다. pgvector 연산자 `<->`.
- 내적 q · d: 클수록 가깝다. pgvector `<#>`는 음수 내적을 돌려준다(작을수록 가깝게 정렬하려고).
- cosine 유사도 q · d / (||q|| ||d||): 클수록 가깝다. pgvector `<=>`는 cosine 거리 1 - cosine을 돌려준다.
- 길이를 1로 맞춘 벡터에서는 ||q - d||^2 = 2 - 2 cos(q, d), q · d = cos(q, d)라 세 순위가 같다.
  pgvector 문서(연산자 표): https://github.com/pgvector/pgvector/blob/v0.8.1/README.md#querying

줄인 것
- index(HNSW, IVFFlat) 없이 모든 문서와 점수를 낸다(exact search). 순위는 index가 근사하기 전의 정답이다.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

EPS = 1e-12  # 0벡터를 0으로 나누지 않게


def l2_distance(q: np.ndarray, docs: np.ndarray) -> np.ndarray:
    """||q - d||. q shape (d,), docs shape (n, d) -> (n,). 작을수록 가깝다."""
    return np.linalg.norm(docs - q, axis=-1)


def inner_product(q: np.ndarray, docs: np.ndarray) -> np.ndarray:
    """q · d. shape (n,). 클수록 가깝다."""
    return docs @ q


def cosine(q: np.ndarray, docs: np.ndarray) -> np.ndarray:
    """q · d / (||q|| ||d||). shape (n,), 값은 -1~1. 클수록 가깝다.

    예: q = (2, 1), d = (4, 1) -> 9 / (2.2361 x 4.1231) = 0.9762
    """
    norms = np.linalg.norm(docs, axis=-1) * np.linalg.norm(q)
    return (docs @ q) / np.maximum(norms, EPS)


# 이름 -> (점수 함수, 큰 값이 가까운가). 점수 함수는 (d,)와 (n, d)를 받아 (n,)을 돌려준다.
METRICS = {
    "l2": (l2_distance, False),
    "ip": (inner_product, True),
    "cosine": (cosine, True),
}


def rank_by(metric: str, q: np.ndarray, docs: Mapping[str, np.ndarray]) -> list[str]:
    """metric으로 가까운 순서의 문서 이름. 점수가 같으면 docs에 적힌 순서를 지킨다."""
    fn, larger_is_closer = METRICS[metric]
    names = list(docs)
    s = fn(q, np.stack([docs[n] for n in names]))
    order = np.argsort(-s if larger_is_closer else s, kind="stable")
    return [names[i] for i in order]


def score_matrix(metric: str, queries: np.ndarray, docs: np.ndarray) -> np.ndarray:
    """질문 여러 개와 문서 전체의 점수. 큰 값이 가깝게 맞춘다(L2는 부호를 뒤집는다).

    queries shape (m, d), docs shape (n, d) -> (m, n)
    """
    if metric == "ip":
        return queries @ docs.T
    if metric == "cosine":
        qn = queries / np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), EPS)
        dn = docs / np.maximum(np.linalg.norm(docs, axis=1, keepdims=True), EPS)
        return qn @ dn.T
    if metric == "l2":
        # ||q - d||^2 = ||q||^2 - 2 q·d + ||d||^2. (m, n) 행렬을 한 번에 만든다.
        sq = (queries**2).sum(1)[:, None] - 2 * queries @ docs.T + (docs**2).sum(1)[None, :]
        return -np.sqrt(np.maximum(sq, 0.0))
    raise ValueError(f"모르는 metric: {metric}")


def angle_degrees(q: np.ndarray, d: np.ndarray) -> float:
    """두 벡터 사이의 각도(도). cosine 1 -> 0도."""
    c = float(np.clip(cosine(q, d[None, :])[0], -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def names_in_order(scores: Sequence[float], names: Sequence[str]) -> str:
    """큰 점수부터 이름을 붙여 쓴 문자열. 예: "CAB"."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    return "".join(names[i] for i in order)
