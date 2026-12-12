"""언어 모델의 loss: 위치마다 "다음 token"의 확률에 -log를 씌워 평균한다(next-token cross-entropy).

lesson 07의 예제를 이어 쓴다. "나는 밥을 먹었다"의 세 위치 logits(LM head 출력)와 정답 token
(입력을 한 칸 옮긴 것: 밥을, 먹었다, <eos>)으로 loss를 내고, logits에 대한 gradient
(p - one_hot) / 위치 수를 손으로 써서 autograd와 맞춘다.

실제(labels를 한 칸 밀어 cross-entropy): https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/loss/loss_utils.py#L53
줄인 것: ignore_index(-100) 처리, batch 1.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

TRACK_DIR = Path(__file__).resolve().parent.parent
if str(TRACK_DIR / "07-lm-head-sampling") not in sys.path:  # lesson 07의 예제를 그대로 쓴다
    sys.path.append(str(TRACK_DIR / "07-lm-head-sampling"))

from lm_head import ANSWERS, E_TOY, H_TOY, VOCAB, lm_logits, softmax  # noqa: E402

TARGETS = np.array([VOCAB.index(a) for a in ANSWERS])  # [2, 4, 0]


def shift_for_next_token(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """입력 ids [T]에서 (예측할 위치 [T-1], 정답 [T-1]). 위치 t의 정답은 ids[t+1]이다.

    HF(ForCausalLMLoss)는 labels=ids 끝에 -100을 붙이고 한 칸 민다. 마지막 위치의 정답은 -100이라
    loss에서 빠진다. 그래서 token T개에서 다음 token 맞히기 문제는 T-1개다.
    """
    return np.arange(len(ids) - 1), ids[1:]


def cross_entropy(logits: np.ndarray, targets: np.ndarray) -> float:
    """logits [N, vocab], 정답 [N] -> 평균 -log p(정답). log-softmax를 안정하게 계산한다."""
    z = logits - logits.max(-1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(-1, keepdims=True))
    return float(-log_p[np.arange(len(targets)), targets].mean())


def ce_grad(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """평균 cross-entropy의 logits에 대한 gradient: (softmax - one_hot) / N."""
    g = softmax(logits)
    g[np.arange(len(targets)), targets] -= 1.0
    return g / len(targets)


def head_step(lr: float) -> tuple[float, float, np.ndarray]:
    """LM head 행렬 E만 학습한다고 치고 한 step: (loss 전, loss 뒤, 새 E).

    logits = H E^T이므로 dL/dE = (dL/dlogits)^T H. 정답 token의 행은 그 위치의 h 쪽으로 당겨진다.
    """
    logits = lm_logits(H_TOY, E_TOY)
    grad_e = ce_grad(logits, TARGETS).T @ H_TOY  # [vocab, hidden], E와 같은 모양
    new_e = E_TOY - lr * grad_e
    before = cross_entropy(logits, TARGETS)
    return before, cross_entropy(lm_logits(H_TOY, new_e), TARGETS), new_e


def hf_vs_numpy_loss(model, ids) -> tuple[float, float]:
    """HF의 model(ids, labels=ids).loss와, 같은 logits로 numpy에서 한 칸 밀어 계산한 loss."""
    import torch

    with torch.no_grad():
        out = model(ids, labels=ids)
    logits = out.logits[0].double().numpy()  # [T, vocab]
    pos, targets = shift_for_next_token(ids[0].numpy())
    return out.loss.item(), cross_entropy(logits[pos], targets)
