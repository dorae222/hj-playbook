"""다음 token 고르기: greedy, temperature, top-k, top-p를 token 네 개짜리 분포에 적용한다.

Hugging Face transformers와 같은 순서로 분포를 고친다: temperature -> top-k -> top-p.
top-p의 누적 확률은 top-k로 남은 token끼리 다시 정규화한 뒤에 더한다(HF의 TopPLogitsWarper는
top-k가 -inf로 지운 logits에 softmax를 다시 씌우므로 이렇게 된다).

실제(적용 순서): https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/generation/utils.py#L1648
실제(top-p): https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/generation/logits_process.py#L502
줄인 것: min_tokens_to_keep 1 고정, batch 1, 확률이 같은 token끼리의 순서는 따지지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TOKENS = ("라면", "치킨", "피자", "샐러드")
LOGITS = np.array([2.0, 1.5, 0.5, -1.0])  # "오늘 저녁은" 다음에 LM head가 냈다고 둔 값(글의 표)
DRAWS = 10_000  # 글의 코드가 뽑은 횟수
SEED = 0


@dataclass(frozen=True)
class Setting:
    """sampling 설정 하나. None이면 그 단계를 건너뛴다."""

    temperature: float = 1.0
    top_k: int | None = None
    top_p: float | None = None


def softmax(z: np.ndarray) -> np.ndarray:
    """1차원 softmax."""
    e = np.exp(z - z.max())
    return e / e.sum()


def shape(logits: np.ndarray, s: Setting) -> np.ndarray:
    """설정 s로 분포를 고친다. 남긴 token만 다시 정규화한 확률을 돌려준다(버린 token은 0)."""
    p = softmax(logits / s.temperature)  # 1. temperature: logits를 T로 나눈다
    order = np.argsort(-p, kind="stable")  # 확률이 큰 순서
    keep = np.ones_like(p, dtype=bool)
    if s.top_k is not None:
        keep[order[s.top_k :]] = False  # 2. top-k: 위에서 k개만
    if s.top_p is not None:
        pk = np.where(keep, p, 0.0) / p[keep].sum()  # 왜: top-k로 남은 것끼리 다시 정규화(HF 순서)
        cum = np.cumsum(pk[order])
        n = int(np.searchsorted(cum, s.top_p) + 1)  # 3. 누적 확률이 처음 top_p 이상인 곳까지
        keep[order[n:]] = False
    q = np.where(keep, p, 0.0)
    return q / q.sum()


def greedy(logits: np.ndarray) -> int:
    """가장 큰 logit의 token 번호. temperature로 나눠도 순서가 같으므로 T와 상관없다."""
    return int(np.argmax(logits))


def kept(q: np.ndarray) -> int:
    """고친 분포에서 확률이 0보다 큰 token 수."""
    return int((q > 0).sum())


def draw_counts(
    logits: np.ndarray, settings: list[Setting | None], n: int = DRAWS, seed: int = SEED
) -> list[np.ndarray]:
    """설정마다 n번 뽑은 횟수. None은 greedy(난수를 쓰지 않는다).

    왜 generator 하나를 차례로 쓰는가: 글의 코드와 같은 순서로 난수를 써야 같은 횟수가 나온다.
    """
    rng = np.random.default_rng(seed)
    out = []
    for s in settings:
        if s is None:
            counts = np.zeros(len(logits), dtype=int)
            counts[greedy(logits)] = n
        else:
            draws = rng.choice(len(logits), size=n, p=shape(logits, s))
            counts = np.bincount(draws, minlength=len(logits))
        out.append(counts)
    return out


# 글의 [4] 표와 같은 순서
DRAW_SETTINGS: list[Setting | None] = [
    None,
    Setting(1.0),
    Setting(0.5),
    Setting(2.0),
    Setting(1.0, top_k=2),
    Setting(1.0, top_p=0.9),
]
