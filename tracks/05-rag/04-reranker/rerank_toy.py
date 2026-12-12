"""Qwen3 Embedding·Reranker 글의 예제: 질문 하나와 문서 넷을 cosine과 reranker 점수로 매긴다.

- 8차원 벡터는 EmbeddingGemma 글의 예제를 그대로 쓴다. 손으로 정한 값이고 모델 출력이 아니다.
- reranker의 (yes, no) logit도 손으로 정한 값이다. 점수 계산만 실제 모델 카드의 식을 따른다.
- 논문 표는 PDF에서 옮겨 적었다(출처는 표마다).
"""

from __future__ import annotations

import numpy as np
from rerank import yes_probability

QUERY = "휴대폰 배터리가 빨리 닳는다"
Q_VEC = np.array([4, 3, 2, 1, 1, 0, 1, 0], dtype=float)  # (8,)
DOC_TITLES = {
    "A": "배터리가 빨리 닳을 때 바꿀 설정",
    "B": "충전기 고르는 법",
    "C": "화면 밝기 줄이기",
    "D": "사과 고르는 법",
}
DOC_VECS = {  # 각 (8,)
    "A": np.array([4, 2, 2, 1, 1, 0, 1, 0], dtype=float),
    "B": np.array([4, 3, 0, 0, 0, 1, 0, 1], dtype=float),
    "C": np.array([2, 3, 2, 1, 0, 0, 1, 0], dtype=float),
    "D": np.array([0, 1, 0, 2, 2, 1, 0, 1], dtype=float),
}
# reranker가 (질문, 문서) 한 쌍을 읽고 마지막 위치에서 낸 (yes, no) logit. 손으로 정한 값
LOGITS = {"A": (3.0, -1.0), "B": (-1.0, 1.5), "C": (1.0, 0.0), "D": (-3.0, 3.0)}

# 멀티모달 글의 예제: "짖는 강아지"와 후보 셋을 함께 읽은 Qwen3-VL-Reranker의 logit(손으로 정함)
VL_LOGITS = {"강아지 사진": (4.0, -1.0), "강아지 클립": (2.5, 0.5), '글 "기타 연주"': (-2.0, 3.0)}

# Qwen3 Embedding 보고서 Table 4: Qwen3-Embedding-0.6B가 고른 상위 100개를 다시 매긴 MTEB-R(영어 검색)
# https://arxiv.org/abs/2506.05176
MTEB_R = {
    "Qwen3-Embedding-0.6B만": 61.82,
    "+ Qwen3-Reranker-0.6B": 65.80,
    "+ Qwen3-Reranker-4B": 69.76,
    "+ Qwen3-Reranker-8B": 69.02,
}
# Qwen3-VL-Embedding 논문 Table 5: Embedding-2B의 상위 100개를 다시 매긴 MMEB-v2 retrieval
# 값 순서는 (Avg, Image, Video, VisDoc). https://arxiv.org/abs/2601.04720
MMEB_RETRIEVAL = {
    "Qwen3-VL-Embedding-2B": (73.4, 74.8, 53.6, 79.2),
    "Qwen3-VL-Reranker-2B": (75.2, 74.0, 53.2, 83.2),
    "Qwen3-VL-Reranker-8B": (79.2, 78.2, 61.0, 85.8),
}
# 같은 논문 Table 6: Embedding-2B의 학습 단계별 MMEB-v2 (Image CLS, Image RET)
STAGES = {
    "s1 contrastive": (71.2, 72.4),
    "s2 reranker에서 distillation": (61.8, 78.8),
    "s3 s1과 s2를 합침": (70.3, 74.8),
}


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def embed_scores() -> dict[str, float]:
    """질문과 문서를 따로 벡터로 만든 뒤의 cosine. {"A": 0.987, ...}"""
    return {k: cosine(Q_VEC, v) for k, v in DOC_VECS.items()}


def rerank_scores(logits: dict[str, tuple[float, float]] = LOGITS) -> dict[str, float]:
    """(yes, no) logit -> yes일 확률."""
    return {k: yes_probability(y, n) for k, (y, n) in logits.items()}


def ranking(scores: dict[str, float]) -> list[str]:
    """점수가 큰 순서. 같으면 넣은 순서."""
    return sorted(scores, key=scores.get, reverse=True)


def gains(table: dict[str, float]) -> dict[str, float]:
    """첫 행과의 차이. 표의 첫 행이 기준(embedding만)이다."""
    base = next(iter(table.values()))
    return {k: round(v - base, 2) for k, v in table.items()}
