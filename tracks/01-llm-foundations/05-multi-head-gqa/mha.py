"""Multi-Head Attention과 Grouped-Query Attention(GQA)을 numpy로 손계산한다.

글 「head를 여러 개 두면 무엇이 달라질까? (Multi-Head Attention)」의 장난감 예제(token 4개, d_model 4)를 그대로 쓴다.

    head_j = softmax(q_j K_j^T / sqrt(d_head)) V_j,   q_j는 q를 d_head칸씩 자른 j번째 조각
    MultiHead = concat(head_1, ..., head_h) W_O
    GQA: Key·Value head 하나를 Query head 여러 개가 같이 읽는다(repeat_kv)

논문: Vaswani et al. 2017, 3.2.2절(Multi-Head). Ainslie et al., "GQA", 2023.
실제 구현(Qwen3, transformers v5.27.1): repeat_kv(L165), o_proj(L272)
  https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L165
줄인 것: 장난감은 q, K, V를 projection 뒤의 값부터 시작한다(글과 같다). batch 없음.
"""

from __future__ import annotations

import numpy as np

TOKENS = ("나는", "어제", "사과를", "먹었다")
Q_LAST = np.array([1.0, 0.0, 1.0, 0.0])  # 글: '먹었다'의 Query
K_TOY = np.array([[4, 0, 0, 0], [0, 2, 0, 0], [0, 0, 4, 0], [0, 0, 0, 2]], dtype=np.float64)
V_TOY = np.array([[2, 0, 1, 1], [0, 1, 0, 0], [1, 1, 0, 2], [0, 0, 1, 0]], dtype=np.float64)
W_O = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1]], dtype=np.float64)


def softmax(z: np.ndarray) -> np.ndarray:
    """마지막 축의 softmax. 최댓값을 빼서 exp가 넘치지 않게 한다."""
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def attend(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Query 하나 [d]가 Key·Value [T, d]를 읽는다. (weight [T], 출력 [d])."""
    w = softmax(k @ q / np.sqrt(q.shape[-1]))
    return w, w @ v


def multi_head(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, n_heads: int
) -> tuple[np.ndarray, list[np.ndarray]]:
    """q [d], K·V [T, d]를 마지막 축에서 n_heads 조각으로 잘라 head마다 attend하고 이어 붙인다.

    반환: (이어 붙인 출력 [d], head마다의 weight [T] 목록). W_O는 곱하지 않는다.
    """
    d_head = q.shape[-1] // n_heads
    outs, weights = [], []
    for j in range(n_heads):
        cut = slice(j * d_head, (j + 1) * d_head)
        w, o = attend(q[cut], k[:, cut], v[:, cut])
        outs.append(o)
        weights.append(w)
    return np.concatenate(outs), weights


def repeat_kv(x: np.ndarray, n_rep: int) -> np.ndarray:
    """[kv_heads, T, d] -> [kv_heads * n_rep, T, d]. KV head마다 연달아 n_rep번 복사한다(0, 0, 1, 1, ...)."""
    return np.repeat(x, n_rep, axis=0)


def gqa(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, causal: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """q [H, T, d], k·v [H_kv, T, d] -> (출력 [T, H, d], weight [H, T, T]).

    Query head h는 KV head h // (H / H_kv)를 읽는다. 실제: eager_attention_forward(L177~L200)
    """
    n_rep = q.shape[0] // k.shape[0]
    k, v = repeat_kv(k, n_rep), repeat_kv(v, n_rep)
    s = q @ k.transpose(0, 2, 1) / np.sqrt(q.shape[-1])  # [H, T, T]
    if causal:
        t = q.shape[1]
        s = s + np.where(np.triu(np.ones((t, t), dtype=bool), k=1), -np.inf, 0.0)
    w = softmax(s)
    return (w @ v).transpose(1, 0, 2), w


def attention_cost(d_model: int, n_heads: int, tokens: int) -> tuple[int, int]:
    """한 layer의 attention parameter 수(W_Q, W_K, W_V, W_O)와 score 내적의 곱셈 수.

    head 크기를 d_model / h로 두면 둘 다 h와 상관없다: 4·d², h · T² · (d/h) = T² · d
    """
    d_head = d_model // n_heads
    return 4 * d_model * d_model, n_heads * tokens * tokens * d_head
