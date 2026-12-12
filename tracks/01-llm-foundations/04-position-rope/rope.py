"""위치를 넣는 두 방법을 numpy로 손계산한다: 더하는 sinusoidal 벡터와 돌리는 RoPE.

글 「Attention은 왜 순서를 모를까? (sinusoidal과 학습형 position embedding)」의 'the dog bites man' 예제와
글 「RoFormer: Enhanced Transformer with Rotary Position Embedding」의 d = 4 예제를 그대로 쓴다.

    sinusoidal: x_m + PE(m),  PE(m)_{2i} = sin(m θ_i), PE(m)_{2i+1} = cos(m θ_i),  θ_i = base^(-2i/d)
    RoPE:       q_m = R(m) q,  k_n = R(n) k,  (R(m) q)·(R(n) k) = q·R(n - m) k

논문: Vaswani et al. 2017, 3.5절(sinusoidal). Su et al., "RoFormer", 2021, 식 (15)와 식 (34).
실제 구현(Qwen3, transformers v5.27.1): inv_freq, rotate_half, apply_rotary_pos_emb
  https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L119
  https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L132
줄인 것: head 하나, batch 없음. 논문과 글은 이웃한 두 칸(0과 1, 2와 3)을 한 쌍으로 돌리고(interleaved),
Hugging Face 구현은 앞 절반과 뒤 절반(i와 i + d/2)을 한 쌍으로 돌린다(rotate_half). 둘 다 이 파일에 있다.
"""

from __future__ import annotations

import numpy as np

BASE = 10000.0  # 논문과 글의 base. 실제: Qwen3-0.6B의 rope_theta는 1,000,000(config.json)

# 글 a: 4차원 단어 벡터. Query = Key = Value = 입력(weight는 단위 행렬)
EMB = {"the": (0, 0, 1, 0), "dog": (1, 0, 0, 1), "bites": (0, 1, 1, 0), "man": (1, 1, 0, 0)}
SENT_A = ("the", "dog", "bites", "man")
SENT_B = ("the", "man", "bites", "dog")

# 글 b(RoFormer): q는 위치 m = 3, k는 위치 n = 1에 둔다
Q_TOY = np.array([1.0, 0.0, 2.0, 1.0])
K_TOY = np.array([1.0, 1.0, 0.0, 2.0])
M_TOY, N_TOY = 3, 1


def inv_freq(d: int, base: float = BASE) -> np.ndarray:
    """쌍마다 한 위치에 도는 각도 θ_i = base^(-2i/d), i = 0..d/2-1. 단위는 radian, 모양 [d/2]."""
    return base ** (-np.arange(0, d, 2) / d)


def sinusoidal(positions: np.ndarray | int, d: int, base: float = BASE) -> np.ndarray:
    """[T] 위치 -> [T, d] 위치 벡터. 짝수 칸은 sin, 홀수 칸은 cos(글과 같은 interleaved 배치)."""
    angle = np.multiply.outer(np.atleast_1d(positions), inv_freq(d, base))  # [T, d/2]
    return np.stack([np.sin(angle), np.cos(angle)], axis=-1).reshape(angle.shape[0], d)


def words(sentence: tuple[str, ...]) -> np.ndarray:
    """단어 이름 -> [T, 4] 입력 행렬."""
    return np.array([EMB[w] for w in sentence], dtype=np.float64)


def self_attention(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Q = K = V = x인 attention. (출력 [T, d], weight [T, T]). mask 없음(모든 token이 서로를 본다)."""
    s = x @ x.T / np.sqrt(x.shape[-1])
    w = np.exp(s - s.max(axis=-1, keepdims=True))
    w /= w.sum(axis=-1, keepdims=True)
    return w @ x, w


def rope_matrix(pos: float, theta: np.ndarray) -> np.ndarray:
    """식 (15): 2×2 회전 블록 d/2개를 대각선에 놓은 [d, d] 행렬. 쌍 i는 pos·θ_i radian 돈다."""
    d = 2 * len(theta)
    r = np.zeros((d, d))
    for i, t in enumerate(theta):
        c, s = np.cos(pos * t), np.sin(pos * t)
        r[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = [[c, -s], [s, c]]
    return r


def rope_interleaved(x: np.ndarray, pos: np.ndarray | float, theta: np.ndarray) -> np.ndarray:
    """식 (34): 행렬 없이 원소끼리 곱한다. x [..., d], pos는 x의 행마다 하나([T]) 또는 하나.

    (x1, x2, x3, x4) -> x * (c1, c1, c2, c2) + (-x2, x1, -x4, x3) * (s1, s1, s2, s2)
    """
    angle = np.multiply.outer(np.asarray(pos, dtype=np.float64), theta)  # [..., d/2]
    cos, sin = np.repeat(np.cos(angle), 2, axis=-1), np.repeat(np.sin(angle), 2, axis=-1)
    swapped = np.stack([-x[..., 1::2], x[..., 0::2]], axis=-1).reshape(x.shape)
    return x * cos + swapped * sin


def rotate_half(x: np.ndarray) -> np.ndarray:
    """Hugging Face의 rotate_half: (x_앞, x_뒤) -> (-x_뒤, x_앞). 칸 i와 칸 i + d/2가 한 쌍이다."""
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def rope_half(x: np.ndarray, pos: np.ndarray | float, theta: np.ndarray) -> np.ndarray:
    """Hugging Face 배치의 RoPE: x * cos + rotate_half(x) * sin, cos = cat(cos θ, cos θ).

    실제: modeling_qwen3.py L123~L127(cos, sin 만들기)과 L160(q_embed)
    """
    angle = np.multiply.outer(np.asarray(pos, dtype=np.float64), theta)
    emb = np.concatenate([angle, angle], axis=-1)  # [..., d]: 앞 절반과 뒤 절반이 같은 각도
    return x * np.cos(emb) + rotate_half(x) * np.sin(emb)


def half_order(d: int) -> np.ndarray:
    """interleaved의 칸 순서를 half 배치로 옮기는 순열: 짝수 칸을 앞에, 홀수 칸을 뒤에.

    x[..., half_order(d)]를 rope_half로 돌린 값 = rope_interleaved(x)[..., half_order(d)]
    """
    return np.concatenate([np.arange(0, d, 2), np.arange(1, d, 2)])


def score(q: np.ndarray, k: np.ndarray, m: float, n: float, theta: np.ndarray) -> float:
    """q를 위치 m, k를 위치 n으로 돌린 뒤의 내적(√d로 나누기 전)."""
    return float(rope_interleaved(q, m, theta) @ rope_interleaved(k, n, theta))
