"""LM head: 마지막 hidden state를 vocab의 행마다 내적해 logits로 바꾸고, softmax로 확률을 낸다.

글의 예제를 그대로 쓴다. vocab 5개, hidden 4차원, 문장 "나는 밥을 먹었다".
LM head의 행 E와 hidden state H는 손으로 따라가기 쉽게 정한 값이고 학습한 값이 아니다.
weight tying이면 LM head의 행렬은 token embedding 행렬과 같다(lesson 02).

실제: https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L435
줄인 것: bias 없음(Qwen3, GPT-2의 LM head도 bias가 없다), batch 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

VOCAB = ("<eos>", "나는", "밥을", "빵을", "먹었다")
INPUTS = ("나는", "밥을", "먹었다")
ANSWERS = ("밥을", "먹었다", "<eos>")  # 학습 문장에서 각 위치 다음에 실제로 온 token

# LM head의 행(vocab 5 x hidden 4). 글의 표 "LM head의 행"
E_TOY = np.array(
    [
        [-1, -1, 1, 0],  # <eos>
        [0, 0, 0, -1],  # 나는
        [0, 1, 1, 1],  # 밥을
        [0, 1, 0, 0],  # 빵을
        [1, -1, -1, 1],  # 먹었다
    ],
    dtype=float,
)
# 마지막 block과 마지막 norm을 지난 hidden state(위치 3 x hidden 4)
H_TOY = np.array([[0, 1, 0, 1], [0, -1, -1, 1], [-1, -1, 1, -1]], dtype=float)
# 분류 head(label 2 x hidden 4): "음식", "다른 주제". 학습이 끝났다고 치고 정한 값
LABELS = ("음식", "다른 주제")
W_CLS = np.array([[0, -1, 1, 0], [1, 0, 0, 1]], dtype=float)
FLOAT32_BYTES = 4  # logits는 보통 float32로 만든다


def softmax(z: np.ndarray) -> np.ndarray:
    """마지막 축의 softmax. 가장 큰 값을 빼서 exp가 넘치지 않게 한다(확률은 같다)."""
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def lm_logits(h: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """hidden [..., d]와 LM head weight [vocab, d] -> logits [..., vocab].

    nn.Linear(d, vocab, bias=False)와 같다. weight의 행 하나가 token 하나의 점수를 매긴다.
    """
    return h @ weight.T


def dot_terms(h: np.ndarray, row: np.ndarray) -> str:
    """내적을 글처럼 항마다 적는다: (-1)(-1) + (-1)(-1) + ... = 3."""
    terms = " + ".join(f"({a:g})({b:g})" for a, b in zip(h, row, strict=True))
    return f"{terms} = {h @ row:g}"


@dataclass(frozen=True)
class HeadSize:
    """모델 하나의 LM head 크기. 값은 각 모델의 config.json과 safetensors 파일에서 읽었다."""

    name: str
    hidden: int
    vocab: int
    tied: bool  # tie_word_embeddings
    total: int  # 모델 전체 parameter 수(tied면 head를 한 번만 센다)

    @property
    def head(self) -> int:
        """LM head 행렬의 원소 수 = hidden x vocab."""
        return self.hidden * self.vocab

    @property
    def share(self) -> float:
        """head가 모델 전체 parameter에서 차지하는 비율."""
        return self.head / self.total


# 글의 표와 같은 값. 실제: 각 모델 폴더의 config.json
GPT2_HEAD = HeadSize("GPT-2", 768, 50_257, True, 124_439_808)
QWEN25_05B_HEAD = HeadSize("Qwen2.5-0.5B", 896, 151_936, True, 494_032_768)
# Qwen3-0.6B: lesson 06에서 센 596,049,920개
QWEN3_HEAD = HeadSize("Qwen3-0.6B", 1024, 151_936, True, 596_049_920)


def logits_bytes(positions: int, vocab: int, dtype_bytes: int = FLOAT32_BYTES) -> int:
    """logits 텐서 [positions, vocab]의 byte 수."""
    return positions * vocab * dtype_bytes
