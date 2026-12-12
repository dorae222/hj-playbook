"""요즘 Transformer block의 두 부품, RMSNorm과 SwiGLU FFN을 numpy로 손계산한다.

글 「요즘 Transformer block은 무엇이 바뀌었을까? (RMSNorm과 SwiGLU)」의 4차원 예제를 그대로 쓴다.

    LayerNorm(x) = γ (x - μ) / σ + β          평균을 빼고 표준편차로 나눈다
    RMSNorm(x)   = γ x / sqrt(mean(x²) + ε)   평균을 빼지 않고 RMS로만 나눈다
    SwiGLU(u)    = (SiLU(u W_gate) ⊙ u W_up) W_down,   SiLU(g) = g σ(g)
    pre-norm block: h = x + Attention(RMSNorm(x)),  out = h + FFN(RMSNorm(h))

논문: Zhang and Sennrich, "Root Mean Square Layer Normalization", NeurIPS 2019, 식 (2)~(4).
      Shazeer, "GLU Variants Improve Transformer", 2020, 식 (6).
실제: Qwen3RMSNorm(L50), Qwen3MLP(L70), Qwen3DecoderLayer.forward(L298~L316)
  https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L50
줄인 것: gain γ는 1, β는 0으로 둔다(학습 전의 값). batch 없이 벡터 하나나 [T, d] 행렬을 받는다.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-6  # Qwen3-0.6B, OLMo 2 7B config.json의 rms_norm_eps

# 글의 예제: block에 들어오는 벡터와, 가정한 attention 출력
X_TOY = np.array([1.0, 0.0, 2.0, 1.0])
ATTN_OUT_TOY = np.array([1.0, 0.0, -1.0, 1.0])
# 글의 FFN 행렬. Hugging Face nn.Linear처럼 [출력, 입력] 모양이라 y = u @ W.T 로 쓴다.
W_GATE = np.array([[1, 0, 1, 0], [-1, 0, -1, 0], [0, 0, 1, 0], [0, 0, 1, -1]], dtype=np.float64)
W_UP = np.array([[1, 0, 0, 0], [1, 0, 1, 0], [0, 0, 0, -1], [1, 0, 0, 0]], dtype=np.float64)
W_DOWN = np.array(
    [[0.5, 0, 0, -0.5], [0, 0.5, 0.5, 0], [0, 0, 0.5, 0.5], [0.5, 0.5, 0, 0]], dtype=np.float64
)


def layer_norm(x: np.ndarray, eps: float = EPS) -> np.ndarray:
    """마지막 축으로 평균을 빼고 표준편차로 나눈다(γ = 1, β = 0)."""
    mu = x.mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(x.var(-1, keepdims=True) + eps)


def rms(x: np.ndarray) -> np.ndarray:
    """마지막 축의 root mean square. 평균을 빼지 않는다."""
    return np.sqrt((x**2).mean(-1, keepdims=True))


def rms_norm(x: np.ndarray, gain: np.ndarray | float = 1.0, eps: float = EPS) -> np.ndarray:
    """RMSNorm. 마지막 축의 제곱 평균에 eps를 더해 나누고 gain을 곱한다.

    실제: Qwen3RMSNorm.forward는 float32로 바꿔 x * rsqrt(mean(x²) + eps)를 계산하고 weight를 곱한다.
    """
    return gain * x / np.sqrt((x**2).mean(-1, keepdims=True) + eps)


def silu(g: np.ndarray) -> np.ndarray:
    """SiLU(g) = g · sigmoid(g). 음수 쪽이 0이 아니라 작은 음수다(가장 작은 값 약 -0.278)."""
    return g / (1.0 + np.exp(-g))


def swiglu(
    u: np.ndarray, w_gate: np.ndarray, w_up: np.ndarray, w_down: np.ndarray
) -> dict[str, np.ndarray]:
    """SwiGLU FFN. 중간값(gate g, up v, 곱 p)과 출력 out을 함께 돌려준다.

    u [..., d], w_gate·w_up [hidden, d], w_down [d, hidden]. 실제: down_proj(act_fn(gate_proj(x)) * up_proj(x))
    """
    g = u @ w_gate.T
    v = u @ w_up.T
    p = silu(g) * v
    return {"g": g, "v": v, "p": p, "out": p @ w_down.T}


def toy_block() -> dict[str, np.ndarray]:
    """글의 pre-norm block 한 번: h = x + attention 출력, out = h + SwiGLU(RMSNorm(h))."""
    h = X_TOY + ATTN_OUT_TOY  # attention 출력은 글에서 가정한 값
    u = rms_norm(h)
    ffn = swiglu(u, W_GATE, W_UP, W_DOWN)
    return {"h": h, "u": u, **ffn, "block_out": h + ffn["out"]}


def ffn_params(d_model: int, hidden: int, gated: bool) -> int:
    """FFN 행렬의 parameter 수. ReLU FFN은 행렬 2개, SwiGLU는 3개(bias 없음)."""
    return (3 if gated else 2) * d_model * hidden


def swiglu_hidden(d_model: int, multiple: int = 128) -> tuple[float, int]:
    """4d에 2/3을 곱한 너비(8d/3)와, 그것을 multiple의 배수로 올린 값. OLMo 2가 쓰는 규칙이다."""
    exact = 8 * d_model / 3
    return exact, int(-(-exact // multiple) * multiple)
