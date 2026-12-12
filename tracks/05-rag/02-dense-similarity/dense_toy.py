"""두 글의 예제 값. 모두 설명용으로 직접 정한 값이고 모델 출력이 아니다.

- 「질문과 가까운 문서는 어떤 거리로 골라야 할까?」: 2차원 질문 q와 문서 A, B, C
- 「Voyage 3 Large의 벡터를 잘라 내고 int8로 바꿔도 같은 문서를 찾을까?」: 8차원 질문과 문서 A~D,
  벡터 크기 표, voyage-3-large 발표값
"""

from __future__ import annotations

import numpy as np

# 거리 글: q와 A, B, C. A는 짧고 가깝고, B는 길고 멀고, C는 방향이 q에 가장 가깝다.
DIST_Q = np.array([2.0, 1.0])
DIST_DOCS = {
    "A": np.array([1.0, 2.0]),
    "B": np.array([2.0, 6.0]),
    "C": np.array([4.0, 1.0]),
}

# 압축 글: 질문 "휴대폰 배터리가 빨리 닳는다"와 문서 네 개(8차원).
SHRINK_Q = np.array([4, 3, 2, 1, 1, 0, 1, 0], float)
SHRINK_DOCS = {
    "A": np.array([4, 2, 2, 1, 1, 0, 1, 0], float),  # 배터리 빨리 닳을 때 설정
    "B": np.array([4, 3, 0, 0, 0, 1, 0, 1], float),  # 충전기 고르는 법
    "C": np.array([2, 3, 2, 1, 0, 0, 1, 0], float),  # 화면 밝기 줄이기
    "D": np.array([0, 1, 0, 2, 2, 1, 0, 1], float),  # 사과 고르는 법
}
SHRINK_KEEP = 4  # 앞 4차원만 남긴다

# 벡터 하나의 크기 표: (이름, 차원, dtype). 크기 = 차원 x 비트 / 8.
SIZE_ROWS = (
    ("Qwen3-Embedding-8B 4096차원 float32", 4096, "float32"),
    ("3072차원 float32", 3072, "float32"),
    ("2048차원 float32", 2048, "float32"),
    ("1024차원 float32", 1024, "float32"),
    ("1024차원 int8", 1024, "int8"),
    ("512차원 binary", 512, "binary"),
)
N_DOCS_INDEX = 1_000_000  # 글의 index 크기 예: 문서 100만 개

# voyage-3-large 발표값(100개 데이터셋 평균 NDCG@10의 상대 차이, %). 출처: Voyage AI 블로그 2025-01-07
# https://blog.voyageai.com/2025/01/07/voyage-3-large/
VOYAGE_REPORTED = (
    ("voyage-3-large 1024 int8", "voyage-3-large 2048 float32", -0.31),
    ("voyage-3-large 1024 int8", "OpenAI text-embedding-3-large 3072 float32", 9.44),
    ("voyage-3-large 512 binary", "OpenAI text-embedding-3-large 3072 float32", 1.16),
)


def unit(v: np.ndarray) -> np.ndarray:
    """길이를 1로 맞춘 벡터."""
    return v / np.linalg.norm(v)


def shrink_unit() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """압축 글의 질문과 문서를 길이 1로 맞춘 값(모델이 내보내는 꼴)."""
    return unit(SHRINK_Q), {k: unit(v) for k, v in SHRINK_DOCS.items()}
