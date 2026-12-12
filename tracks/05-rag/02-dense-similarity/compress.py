"""벡터를 줄이는 세 가지: 앞 차원만 남기기(Matryoshka), int8, binary. 그리고 index 크기 계산.

- 앞 차원 자르기: Matryoshka Representation Learning(Kusupati et al., NeurIPS 2022)으로 학습한 모델은
  앞 m차원만 써도 순위가 대체로 남는다. https://arxiv.org/abs/2205.13147
- int8: 글의 예제처럼 길이 1인 벡터의 값에 127을 곱해 반올림하는 규칙(`to_int8`)과, 차원마다 값의
  범위를 보고 256칸으로 나누는 규칙(`to_int8_calibrated`)을 둔다.
  sentence-transformers의 quantize_embeddings(precision="int8")와 같은 식이다: calibration 벡터에서
  차원마다 최솟값과 최댓값을 구해 255로 나눈 칸 너비로 floor하고 128을 뺀다.
  https://github.com/UKPLab/sentence-transformers/blob/v6.3.0/sentence_transformers/util/quantization.py#L548
- binary: 0보다 크면 1, 아니면 0(voyage-3-large 문서의 규칙). 가까움은 같은 비트 수(차원 - Hamming 거리).
  https://docs.voyageai.com/docs/flexible-dimensions-and-quantization

줄인 것
- 비트를 byte로 묶지 않는다(np.packbits를 쓰지 않음). 크기는 `vector_bytes`로 따로 센다.
"""

from __future__ import annotations

import numpy as np

INT8_SCALE = 127  # 길이 1인 벡터의 값은 -1~1이므로 127을 곱하면 int8 범위에 든다
INT8_LEVELS = 255  # 가장 큰 칸 번호. 칸 번호 0..255에서 128을 빼 -128..127
BITS = {"float32": 32, "int8": 8, "binary": 1}


def truncate(x: np.ndarray, dim: int, renormalize: bool = False) -> np.ndarray:
    """앞 dim차원만 남긴다. shape (..., d) -> (..., dim).

    renormalize면 잘라 낸 뒤 길이를 다시 1로 맞춘다. cosine 순위는 바뀌지 않고 내적 순위만 바뀐다.
    """
    out = x[..., :dim]
    if renormalize:
        out = out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-12)
    return out


def to_int8(x: np.ndarray, scale: float = INT8_SCALE) -> np.ndarray:
    """값에 scale을 곱해 반올림하고 -128~127로 자른다. 글의 예: 0.709 -> 90."""
    return np.clip(np.round(x * scale), -128, 127).astype(np.int8)


def int8_ranges(calib: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """차원마다 (최솟값, 칸 너비 = (최댓값 - 최솟값) / 255). calib shape (n, d) -> 두 배열 모두 (d,)."""
    lo, hi = calib.min(axis=0), calib.max(axis=0)
    return lo, (hi - lo) / INT8_LEVELS


def to_int8_calibrated(x: np.ndarray, lo: np.ndarray, step: np.ndarray) -> np.ndarray:
    """차원마다 lo부터 step 간격의 칸 번호(0~255, floor)에서 128을 뺀 int8. shape은 x와 같다."""
    step = np.where(
        step == 0, 1.0, step
    )  # 값이 하나뿐인 차원은 칸 너비 1(sentence-transformers와 같음)
    idx = np.clip(np.floor((x - lo) / step), 0, INT8_LEVELS)
    return (idx - 128).astype(np.int8)


def dequantize_int8(codes: np.ndarray, lo: np.ndarray, step: np.ndarray) -> np.ndarray:
    """to_int8_calibrated의 반대: 칸의 가운데 값으로 되돌린다. float32, shape은 codes와 같다.

    칸 번호끼리 바로 내적하면 차원마다 칸 너비(step)와 시작점(lo)이 달라 점수가 비뚤어진다.
    """
    step = np.where(step == 0, 1.0, step)
    return ((codes.astype(np.float32) + 128 + 0.5) * step + lo).astype(np.float32)


def to_bits(x: np.ndarray) -> np.ndarray:
    """0보다 크면 1, 아니면 0. dtype uint8, shape은 그대로."""
    return (x > 0).astype(np.uint8)


def same_bits(qb: np.ndarray, db: np.ndarray) -> np.ndarray:
    """같은 위치의 비트가 같은 수. qb shape (d,) 또는 (m, d), db (n, d) -> (n,) 또는 (m, n).

    같은 비트 수 = d - Hamming 거리. 비트를 -1/+1로 바꾸면 내적 = 2 x 같은 비트 수 - d라서 행렬곱으로 센다.
    """
    q = qb.astype(np.int32) * 2 - 1
    d = db.astype(np.int32) * 2 - 1
    d_dim = db.shape[-1]
    return (q @ d.T + d_dim) // 2


def vector_bytes(dim: int, dtype: str) -> float:
    """벡터 하나의 byte 수 = 차원 x 비트 / 8. 예: 1024차원 int8 -> 1,024 byte."""
    return dim * BITS[dtype] / 8


def index_size_text(n_bytes: float) -> str:
    """byte 수를 글의 표 꼴로. 1e9 이상은 GB(소수 둘째 자리), 아니면 MB(정수)."""
    if n_bytes >= 1e9:
        return f"{n_bytes / 1e9:.2f} GB"
    return f"{n_bytes / 1e6:.0f} MB"
