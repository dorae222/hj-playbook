"""학습한 길이보다 긴 입력을 위해 RoPE의 각도를 줄이는 세 방법(PI, NTK-aware, YaRN)을 손계산한다.

글 「학습한 길이보다 긴 문장은 어떻게 읽을까? (YaRN)」의 장난감 예제(d = 4, L = 256 -> 1024)를 그대로 쓴다.

    PI:    θ_i / s                                모든 쌍을 똑같이 느리게
    NTK:   base' = base · s^(d/(d-2))             base를 키워 느린 쌍일수록 더 느리게
    YaRN:  (1 - γ(r_i)) θ_i / s + γ(r_i) θ_i,     r_i = L / (2π/θ_i), γ = clip((r - α)/(β - α), 0, 1)
           그리고 score에 1/t,  √(1/t) = 0.1 ln s + 1

논문: Peng et al., "YaRN: Efficient Context Window Extension of Large Language Models", 2023,
      식 (11)(γ), 식 (13)(h(θ)), 식 (15)(t). Chen et al., "Extending Context Window ... via Positional
      Interpolation", 2023(PI).
실제 구현(transformers v5.27.1): _compute_yarn_parameters
  https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/modeling_rope_utils.py#L368
줄인 것: 실제 구현은 경계 차원을 정수로 내림·올림하고 ramp를 차원 번호로 만든다. 여기서는 논문 식 그대로 r로 만든다.
Qwen3-0.6B는 기본 설정에서 rope 확장을 쓰지 않는다(config의 rope_scaling 없음).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rope import BASE, inv_freq, score


@dataclass(frozen=True)
class Extension:
    """늘리기 설정. 기본값은 글의 예제."""

    d: int = 4
    train_len: int = 256  # 글: 학습 길이 L
    scale: float = 4.0  # 글: s = L'/L = 1024/256
    alpha: float = 1.0  # 논문: LLaMA에 권한 값
    beta: float = 32.0  # 논문: LLaMA에 권한 값
    base: float = BASE


def wavelength(theta: np.ndarray) -> np.ndarray:
    """쌍마다 한 바퀴 도는 데 걸리는 token 수 λ = 2π/θ."""
    return 2 * np.pi / theta


def pi_theta(cfg: Extension) -> np.ndarray:
    """Position Interpolation: 모든 쌍의 각도를 s로 나눈다."""
    return inv_freq(cfg.d, cfg.base) / cfg.scale


def ntk_base(cfg: Extension) -> float:
    """NTK-aware: 가장 느린 쌍이 꼭 s배 느려지도록 base를 키운다. base · s^(d/(d-2))."""
    return cfg.base * cfg.scale ** (cfg.d / (cfg.d - 2))


def ramp(cfg: Extension) -> np.ndarray:
    """식 (11)의 γ(r). 학습 길이 안에서 β바퀴 넘게 도는 쌍은 1(그대로), α바퀴도 못 도는 쌍은 0(PI처럼)."""
    r = cfg.train_len / wavelength(inv_freq(cfg.d, cfg.base))
    return np.clip((r - cfg.alpha) / (cfg.beta - cfg.alpha), 0.0, 1.0)


def yarn_theta(cfg: Extension) -> np.ndarray:
    """식 (13): 빠른 쌍은 그대로, 느린 쌍은 s로 나누고, 그 사이는 섞는다."""
    theta, g = inv_freq(cfg.d, cfg.base), ramp(cfg)
    return (1 - g) * theta / cfg.scale + g * theta


def yarn_inv_temperature(scale: float) -> float:
    """식 (15)의 √(1/t) = 0.1 ln s + 1. q와 k에 한 번씩 곱하므로 score에는 제곱(1/t)이 곱해진다."""
    return 0.1 * np.log(scale) + 1.0


def query_weights(
    q: np.ndarray, k: np.ndarray, m: int, theta: np.ndarray, inv_t: float = 1.0
) -> tuple[np.ndarray, float]:
    """위치 m의 Query가 위치 0..m의 같은 Key를 볼 때의 attention weight와 엔트로피(nat).

    score에 1/t를 곱하면 softmax가 날카로워진다(엔트로피가 준다). 글의 temperature 표.
    """
    s = np.array([score(q, k, m, n, theta) for n in range(m + 1)]) * inv_t / np.sqrt(len(q))
    w = np.exp(s - s.max())
    w /= w.sum()
    return w, float(-(w * np.log(w)).sum())
