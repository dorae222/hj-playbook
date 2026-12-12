"""Embedding: token id를 행 번호로 써서 행렬의 행을 꺼낸다. numpy로 손계산한다.

글 「token id는 어떻게 벡터가 될까?」의 장난감 예제(token 4개, 4차원)를 그대로 쓴다.
- 꺼내기(lookup)는 one-hot @ E와 같다. 실제 구현은 곱셈 없이 행만 복사한다.
- backward에서 gradient는 입력에 나온 행에만 쌓인다. 같은 id가 두 번 나오면 두 번 더한다.

실제 구현:
- PyTorch `torch.nn.Embedding`(F.embedding): https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html
- Qwen3의 `embed_tokens`(nn.Embedding(vocab_size, hidden_size)):
  https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L339
줄인 것: padding_idx, max_norm, sparse gradient는 다루지 않는다.
"""

from __future__ import annotations

import numpy as np

# 글의 vocab: id 0 강아지, 1 자동차, 2 고양이, 3 트럭
TOKENS = ("강아지", "자동차", "고양이", "트럭")

# 글의 Embedding 행렬(4 × 4). 동물은 앞 두 열, 탈것은 뒤 두 열이 크도록 손으로 정한 값
TOY_E = np.array(
    [
        [0.8, 0.6, 0.1, 0.0],  # 0 강아지
        [0.0, 0.1, 0.9, 0.5],  # 1 자동차
        [0.7, 0.7, 0.0, 0.1],  # 2 고양이
        [0.1, 0.0, 0.8, 0.6],  # 3 트럭
    ],
    dtype=np.float32,
)

# 글의 gradient 예제: 입력 [고양이, 강아지, 고양이]와 위치마다 위에서 흘러온 gradient(3 × 4)
GRAD_IDS = (2, 0, 2)
GRAD_OUT = np.array(
    [[0.1, -0.2, 0.0, 0.3], [0.2, 0.1, -0.1, 0.0], [-0.3, 0.1, 0.2, 0.1]], dtype=np.float32
)
GRAD_LR = 0.5  # 글의 SGD 학습률

# GPT-2 config(openai-community/gpt2): vocab_size 50257, n_embd 768
GPT2_VOCAB = 50_257
GPT2_DIM = 768


def lookup(table: np.ndarray, ids: list[int] | np.ndarray) -> np.ndarray:
    """ids의 행을 차례로 꺼낸다. [vocab, d], [n] -> [n, d]. 곱셈은 없다."""
    return table[np.asarray(ids)]


def one_hot(ids: list[int] | np.ndarray, vocab: int) -> np.ndarray:
    """[n] -> [n, vocab]. 자기 id 위치만 1이다."""
    out = np.zeros((len(ids), vocab), dtype=np.float32)
    out[np.arange(len(ids)), np.asarray(ids)] = 1.0
    return out


def cosine_matrix(rows: np.ndarray) -> np.ndarray:
    """[n, d] -> [n, n]. 행끼리의 cosine similarity(내적 / 길이의 곱)."""
    unit = rows / np.linalg.norm(rows, axis=1, keepdims=True)
    return unit @ unit.T


def embedding_grad(ids: list[int] | np.ndarray, grad_out: np.ndarray, vocab: int) -> np.ndarray:
    """lookup의 backward. [n], [n, d] -> [vocab, d].

    왜 np.add.at인가: grad[ids] += grad_out은 같은 id가 두 번 나오면 한 번만 더한다.
    add.at은 나온 횟수만큼 모두 더한다(PyTorch의 embedding_backward도 같은 일을 한다).
    """
    grad = np.zeros((vocab, grad_out.shape[1]), dtype=grad_out.dtype)
    np.add.at(grad, np.asarray(ids), grad_out)
    return grad


def sgd_step(table: np.ndarray, grad: np.ndarray, lr: float) -> np.ndarray:
    """SGD 한 step: table - lr * grad. gradient가 0인 행은 그대로다."""
    return table - lr * grad


def embedding_params(vocab: int, dim: int) -> int:
    """Embedding 행렬의 parameter 수 = 행 수 × 열 수."""
    return vocab * dim
