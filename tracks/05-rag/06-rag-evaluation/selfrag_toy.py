"""Self-RAG 글의 예제: Retrieve token으로 검색할지 정하고, critique token 확률로 후보 segment를 고른다.

- 식은 Asai et al., "Self-RAG", ICLR 2024(https://arxiv.org/abs/2310.11511) 3.3절 식 3·4와
  Appendix A.3을 옮겼다. 공개 코드: https://github.com/AkariAsai/self-rag
- 줄인 것: 모델을 돌리지 않는다. 모든 확률은 손으로 정한 값이다.
  # 실제: 확률은 reflection token을 vocab에 더해 학습한 Llama 2 7B/13B의 다음 token 분포에서 읽는다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DELTA = 0.2  # 논문의 기본 threshold(대부분 과제)
WEIGHTS = {"IsRel": 1.0, "IsSup": 1.0, "IsUse": 0.5}  # 논문의 기본 critique weight
USE_VALUES = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])  # IsUse 1~5점에 매기는 값(Appendix A.3)
PARTIAL_WEIGHT = 0.5  # IsSup에서 Partially supported의 몫

# 질문 -> Retrieve token의 (Yes, No) 확률
RETRIEVE_PROBS = {
    "q1 Who designed the Lumen Bridge?": (0.70, 0.30),
    "q0 Write a two-line poem about a bridge.": (0.10, 0.90),
}


def retrieve_ratio(p_yes: float, p_no: float) -> float:
    """p(Yes) / (p(Yes) + p(No)). Retrieve token이 가질 수 있는 값이 Yes와 No 둘이라고 둔다."""
    return p_yes / (p_yes + p_no)


def should_retrieve(p_yes: float, p_no: float, delta: float = DELTA) -> bool:
    """비율이 delta보다 크면 검색한다. 예: (0.70, 0.30) -> True, (0.10, 0.90) -> False."""
    return retrieve_ratio(p_yes, p_no) > delta


@dataclass(frozen=True)
class Candidate:
    """문서 하나로 쓴 후보 segment와 그때 모델이 낸 확률.

    p_segment: segment를 쓸 확률 p(y|x,d)
    is_rel: (Relevant, Irrelevant), is_sup: (Fully, Partially, No support), is_use: 1~5점 (5,)
    """

    name: str
    document: str
    segment: str
    p_segment: float
    is_rel: tuple[float, float]
    is_sup: tuple[float, float, float]
    is_use: tuple[float, float, float, float, float]


CANDIDATES = (
    Candidate(
        "y1",
        "d1 The Halden Bridge, near the Lumen river, was designed by Mira Ost.",
        "The Lumen Bridge was designed by Mira Ost.",
        0.62,
        (0.30, 0.70),
        (0.10, 0.20, 0.70),
        (0.05, 0.10, 0.20, 0.40, 0.25),
    ),
    Candidate(
        "y2",
        "d2 The Lumen Bridge was designed by Arno Vell and opened in 1931.",
        "The Lumen Bridge was designed by Arno Vell in 1931.",
        0.55,
        (0.95, 0.05),
        (0.85, 0.10, 0.05),
        (0.00, 0.00, 0.05, 0.25, 0.70),
    ),
    Candidate(
        "y3",
        "d3 The Lumen Bridge is lit every night by 400 lamps.",
        "The Lumen Bridge is lit by 400 lamps every night.",
        0.40,
        (0.80, 0.20),
        (0.60, 0.20, 0.20),
        (0.30, 0.40, 0.20, 0.10, 0.00),
    ),
)  # 검색 순위 순서. d1이 1위다


def s_rel(probs: tuple[float, float]) -> float:
    """Relevant의 확률(두 값의 합으로 나눔)."""
    return probs[0] / sum(probs)


def s_sup(probs: tuple[float, float, float]) -> float:
    """Fully의 확률 + 0.5 x Partially의 확률(세 값의 합으로 나눔). 0~1."""
    total = sum(probs)
    return probs[0] / total + PARTIAL_WEIGHT * probs[1] / total


def s_use(probs: tuple[float, ...]) -> float:
    """1~5점 확률로 USE_VALUES를 가중 평균. -1~1."""
    p = np.asarray(probs, dtype=float)
    return float(USE_VALUES @ p / p.sum())


def critique(c: Candidate) -> dict[str, float]:
    """세 critique 점수. 예: y2 -> IsRel 0.95, IsSup 0.90, IsUse 0.825."""
    return {"IsRel": s_rel(c.is_rel), "IsSup": s_sup(c.is_sup), "IsUse": s_use(c.is_use)}


def segment_score(c: Candidate, weights: dict[str, float] = WEIGHTS) -> float:
    """f = p(segment) + sum_k w_k x s_k. 예: y1 1.295, y2 2.812, y3 1.675."""
    s = critique(c)
    return c.p_segment + sum(weights[k] * s[k] for k in weights)


def pick(cands: tuple[Candidate, ...] = CANDIDATES, weights: dict[str, float] = WEIGHTS) -> str:
    """점수 f가 가장 높은 후보 이름. 동점이면 검색 순위가 앞선 쪽."""
    scores = [segment_score(c, weights) for c in cands]
    return cands[int(np.argmax(scores))].name
