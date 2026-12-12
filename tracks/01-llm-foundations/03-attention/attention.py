"""Scaled dot-product attention과 causal mask를 numpy로 손계산한다.

글 「Attention은 token끼리 정보를 어떻게 주고받을까? (Query, Key, Value)」와
「미래를 가리는 한 줄: Masked(causal) Attention」의 장난감 예제(token 4개, 4차원)를 그대로 쓴다.

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k) + M) V,   M은 가릴 칸에 -inf

논문: Vaswani et al., "Attention Is All You Need", 2017, 3.2.1절(식 1), 3.2.3절(mask).
실제 구현(Qwen3, transformers v5.27.1): eager_attention_forward
  https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L177
줄인 것: head 하나, batch 없음, dropout 없음. 여러 head와 GQA는 lesson 05에서 다룬다.
"""

from __future__ import annotations

import numpy as np

TOKENS = ("나는", "사과를", "먹고", "싶다")

# 글의 입력 벡터(token 4개 × 4차원). 행이 token이다
X = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.float64)

# 글의 projection 행렬. Q = X @ W_Q처럼 입력 행에 오른쪽에서 곱한다
W_Q = np.array([[1, 0, 0, 1], [0, 1, 1, 0], [1, 0, 1, 0], [0, 1, 0, 1]], dtype=np.float64)
W_K = np.array([[1, 0, 1, 0], [0, 1, 0, 0], [0, 1, 1, 0], [1, 0, 0, 1]], dtype=np.float64)
W_V = np.array([[1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 1, 1], [1, 0, 0, 1]], dtype=np.float64)

PIZZA = np.array([1, 0, 0, 1], dtype=np.float64)  # 글: '사과를'(1번 자리)을 '피자를'로 바꾼 입력
PEEL = np.array([0, 1, 1, 0], dtype=np.float64)  # 글: '먹고'(2번 자리)를 '깎고'로 바꾼 입력


def project(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """[T, d] 입력을 Query, Key, Value로 바꾼다. 셋 다 [T, d]."""
    return x @ W_Q, x @ W_K, x @ W_V


def softmax(scores: np.ndarray) -> np.ndarray:
    """마지막 축의 softmax. 최댓값을 빼도 결과는 같고 exp가 넘치지 않는다. -inf 칸은 0이 된다."""
    shifted = scores - scores.max(axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=-1, keepdims=True)


def causal_mask(t: int) -> np.ndarray:
    """[T, T] bool. True인 칸(대각선 위, 곧 자기보다 뒤의 Key)을 가린다."""
    return np.triu(np.ones((t, t), dtype=bool), k=1)


def scores(q: np.ndarray, k: np.ndarray) -> np.ndarray:
    """[Tq, d], [Tk, d] -> [Tq, Tk]. 내적을 sqrt(d)로 나눈다(d가 커져도 softmax가 한 칸에 쏠리지 않게)."""
    return q @ k.T / np.sqrt(q.shape[-1])


def attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    mask: np.ndarray | None = None,
    fill: float = -np.inf,
) -> tuple[np.ndarray, np.ndarray]:
    """softmax(q k^T / sqrt(d) + M) v. (출력 [Tq, d_v], weight [Tq, Tk])를 돌려준다.

    fill: 가린 칸의 score에 **더할** 값(M). 실제 구현도 score에 mask를 더한다(L191).
    -inf 대신 그 dtype의 가장 작은 수를 쓰기도 한다.
    """
    s = scores(q, k)
    if mask is not None:
        s = s + np.where(mask, fill, 0.0)
    w = softmax(s)
    return w @ v, w


def self_attention(x: np.ndarray, causal: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """글의 W_Q, W_K, W_V로 x 전체의 self-attention을 한다."""
    q, k, v = project(x)
    return attention(q, k, v, causal_mask(len(x)) if causal else None)


def replace_row(x: np.ndarray, pos: int, row: np.ndarray) -> np.ndarray:
    """x의 pos번째 token 입력만 row로 바꾼 사본."""
    out = x.copy()
    out[pos] = row
    return out
