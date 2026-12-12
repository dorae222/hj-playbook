"""멀티모달 embedding 글의 예제: 짝 네 쌍을 InfoNCE로 학습하고, false negative를 mask와 multi-positive로 다룬다.

embedding 모델(bi-encoder)은 batch 안의 다른 짝을 오답으로 쓰는 contrastive 학습으로 만든다. reranker가 고치는
순서는 이 학습이 남긴 것이므로, reranker 전에 embedding이 무엇을 학습했는지 본다.

예제
- query 넷과 후보 넷의 4차원 벡터는 글이 정한 값이다. 모델 대신 이 벡터 여덟 개를 SGD로 직접 움직인다.
- 학습률 0.1, temperature 0.1(글이 정한 값).

실제 코드와 논문
- InfoNCE: van den Oord et al., 2018. https://arxiv.org/abs/1807.03748
- mask 규칙(오답 점수가 정답 + 0.1보다 크면 분모에서 뺀다): Qwen3-VL-Embedding 논문.
  https://arxiv.org/abs/2601.04720
- multi-positive loss(같은 대상을 가리키는 후보를 모두 정답으로): Omni2Vec 논문.
  https://arxiv.org/abs/2612.09747
  # 실제: 두 논문은 VLM 전체를 LoRA로 학습하고 batch도 훨씬 크다. temperature는 Omni2Vec이 0.02.

torch는 학습 함수 안에서만 import한다. cosine 표와 softmax는 numpy로 계산한다.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

NAMES_Q = (
    '글 "짖는 강아지"',
    "영상 기타 치는 클립",
    "이미지 빨간 버스 사진",
    '글 "공원에서 뛰는 개"',
)
NAMES_D = (
    "이미지 강아지 사진",
    '글 "기타 연주"',
    '글 "도시를 달리는 빨간 버스"',
    "영상 강아지 클립",
)
Q0 = ((0.6, 0.2, 0.1, 0.7), (0.1, 0.8, 0.5, 0.2), (0.2, 0.3, 0.9, 0.1), (0.3, 0.3, 0.5, 0.6))
D0 = ((0.7, 0.1, 0.6, 0.2), (0.1, 0.6, 0.1, 0.7), (0.1, 0.3, 0.6, 0.6), (0.4, 0.2, 0.3, 0.8))
TAU = 0.1  # temperature, 글이 정한 값
LR = 0.1  # SGD 학습률, 글이 정한 값
MASK_MARGIN = 0.1  # Qwen3-VL-Embedding 논문의 값
# multi-positive에서 q1("짖는 강아지")과 q4("공원에서 뛰는 개")는 같은 대상(개)이라 d1, d4가 모두 정답
POSITIVES = {0: (0, 3), 3: (0, 3)}
TAUS = (1.0, 0.5, 0.1, 0.05, 0.02)  # 글의 temperature 표

Kind = Literal["InfoNCE", "mask", "multi"]


def unit_rows(x) -> np.ndarray:
    """행마다 길이 1. shape (n, d) -> (n, d)."""
    x = np.asarray(x, dtype=float)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def cosine_table(q=Q0, d=D0) -> np.ndarray:
    """query x 후보 cosine. shape (4, 4), 정답은 대각선."""
    return unit_rows(q) @ unit_rows(d).T


def softmax(s: np.ndarray, tau: float) -> np.ndarray:
    """s / tau의 softmax. 가장 큰 값을 빼서 exp가 넘치지 않게 한다. shape는 입력과 같다."""
    z = s / tau
    e = np.exp(z - z.max())
    return e / e.sum()


def diagonal_hits(s) -> int:
    """행마다 가장 높은 열이 대각선(짝)인 행의 수."""
    s = np.asarray(s)
    return int(sum(int(np.argmax(s[i])) == i for i in range(len(s))))


def mask_drops(s) -> dict[int, list[int]]:
    """mask 규칙이 분모에서 빼는 열. {행: [열, ...]}, 빼는 열이 없는 행은 넣지 않는다."""
    s = np.asarray(s)
    out = {}
    for i in range(len(s)):
        cols = [j for j in range(len(s)) if j != i and s[i, j] > s[i, i] + MASK_MARGIN]
        if cols:
            out[i] = cols
    return out


def row_losses(s, kind: Kind = "InfoNCE"):
    """행마다 loss. s는 cosine 표(torch tensor, (4, 4)). 반환 shape (4,).

    L_i = -log( sum_{j in P_i} exp(s_ij / tau) / sum_{j in keep_i} exp(s_ij / tau) )
    InfoNCE는 P_i = {i}, keep_i = 전체. mask는 keep_i에서 너무 높은 오답을 뺀다.
    multi는 P_i에 같은 대상을 가리키는 열을 모두 넣는다. P_i가 하나면 InfoNCE와 같다.
    """
    import torch

    out = []
    for i in range(s.shape[0]):
        z = s[i] / TAU
        keep = torch.ones(s.shape[1], dtype=torch.bool)
        if kind == "mask":
            keep = (
                s[i] <= s[i, i] + MASK_MARGIN
            ).detach()  # 어떤 열을 뺄지는 gradient 밖에서 정한다
            keep[i] = True
        pos = list(POSITIVES.get(i, (i,))) if kind == "multi" else [i]
        out.append(torch.logsumexp(z[keep], 0) - torch.logsumexp(z[pos], 0))
    return torch.stack(out)


def scores_t(q, d):
    """torch 판 cosine 표. q, d shape (4, 4)."""
    return (q / q.norm(dim=1, keepdim=True)) @ (d / d.norm(dim=1, keepdim=True)).T


def train(kind: Kind = "InfoNCE", steps: int = 200) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """벡터 여덟 개를 steps번 SGD로 움직인다. 반환: (학습 뒤 cosine 표, 후보 단위 벡터, step마다 mask가 뺀 열)."""
    import torch

    q = torch.tensor(Q0, dtype=torch.float32, requires_grad=True)
    d = torch.tensor(D0, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.SGD([q, d], lr=LR)
    drops = []
    for _ in range(steps):
        opt.zero_grad()
        s = scores_t(q, d)
        drops.append(mask_drops(s.detach().numpy()))
        row_losses(s, kind).mean().backward()
        opt.step()
    with torch.no_grad():
        s = scores_t(q, d).numpy()
        du = (d / d.norm(dim=1, keepdim=True)).numpy()
    return s, du, drops


def mean_loss(s: np.ndarray, kind: Kind = "InfoNCE") -> float:
    import torch

    return float(row_losses(torch.tensor(s), kind).mean())
