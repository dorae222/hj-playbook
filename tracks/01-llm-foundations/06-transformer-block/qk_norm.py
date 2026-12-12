"""QK-Norm: Query와 Key를 내적하기 전에 RMSNorm으로 길이를 맞춘다.

글 「Query와 Key도 정규화하면? (QK-Norm과 학습 안정성)」의 예제를 그대로 쓴다.
token 4개, 4차원, head 2개(head마다 2차원). '먹었다'의 Query가 head 2(뒤 두 칸)에서 네 Key를 본다.

    score = (RMSNorm(c q) · RMSNorm(c k)) / sqrt(d_head)   c가 몇이든 같다

정규화를 거는 범위가 모델마다 다르다.
- OLMo 2: q_proj 출력 전체(모든 head)에 한 번 건 뒤 head로 나눈다. 글의 예제가 이 순서다.
- Qwen3: head로 나눈 뒤 head마다(head_dim 128칸) 건다.
  실제: Qwen3Attention.__init__의 q_norm(L229), forward(L245)
  https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L229
논문: Team OLMo, "2 OLMo 2 Furious", 2025. Dehghani et al., "Scaling Vision Transformers to 22 Billion
      Parameters", 2023(score가 커져 학습이 깨진 예와 QK-Norm).
"""

from __future__ import annotations

import numpy as np
from block import rms_norm

# 글(05 lesson의 mha.py와 같은 값): '먹었다'의 Query와 네 token의 Key
Q_LAST = np.array([1.0, 0.0, 1.0, 0.0])
K_TOY = np.array([[4, 0, 0, 0], [0, 2, 0, 0], [0, 0, 4, 0], [0, 0, 0, 2]], dtype=np.float64)
HEAD2 = slice(2, 4)  # head 2가 쓰는 칸
D_HEAD = 2


def softmax(z: np.ndarray) -> np.ndarray:
    """마지막 축 softmax. 가장 큰 값을 빼서 exp가 넘치지 않게 한다."""
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def head2_attention(
    q: np.ndarray, k: np.ndarray, scale: float = 1.0, norm: str = "none", gain: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """W_Q, W_K가 scale배 커졌을 때 head 2의 (score [T], weight [T]).

    norm: "none"(정규화 없음), "all"(OLMo 2처럼 4칸 전체), "head"(Qwen3처럼 head 2의 2칸만).
    """
    q, k = scale * q, scale * k  # weight가 c배면 Query와 Key도 c배
    if norm == "all":
        q, k = rms_norm(q, gain), rms_norm(k, gain)
    q2, k2 = q[HEAD2], k[:, HEAD2]
    if norm == "head":
        q2, k2 = rms_norm(q2, gain), rms_norm(k2, gain)
    s = k2 @ q2 / np.sqrt(D_HEAD)
    return s, softmax(s)


def gain_for(target: float, step: float = 0.001) -> float:
    """QK-Norm 뒤 '사과를'의 weight가 target에 처음 닿는 gain(1부터 step씩 올린다)."""
    for g in np.arange(1.0, 3.0, step):
        if head2_attention(Q_LAST, K_TOY, norm="all", gain=g)[1][2] >= target:
            return round(float(g), 3)
    raise ValueError("3 안에서 찾지 못했다")
