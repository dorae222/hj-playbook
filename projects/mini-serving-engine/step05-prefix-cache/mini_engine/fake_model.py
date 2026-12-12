"""GPU 없이 도는 가짜 언어 모델. 입력과 출력의 shape만 실제 모델(Qwen3-0.6B)과 같다.

이 프로젝트가 보려는 것은 모델의 품질이 아니라 engine이 모델에 무엇을 넘기고 무엇을 받는지다.
그래서 모델은 다음 성질만 지키면 된다.

1. 입력 token n개를 받으면 hidden states (n, 1024)를 낸다.
2. 위치마다 Key·Value를 만들어 KV cache에 적고, attention은 그 요청의 앞 위치 KV를 모두 읽는다.
3. 같은 입력이면 늘 같은 출력이 나온다(seed 고정).
4. logits는 요청마다 마지막 위치 한 행에서만 만든다: (1, 151936).

짝이 되는 실제 코드: vLLM이 돌리는 모델 클래스(Qwen3의 경우 `Qwen3ForCausalLM`)
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/model_executor/models/qwen3.py

실제 Qwen3-0.6B는 layer 28개, attention head 16개(KV head 8개), head 차원 128이고 가중치는 bf16이다.
여기서는 layer 두 개, layer마다 head 하나, head 차원 16짜리 attention으로 줄이고 float32 numpy로 계산한다.

앞 단계(step03)에서 `NullModel`을 더했다. 계산을 건너뛰고 shape만 맞춘 0을 낸다. scheduler가 보는 것은
token 수뿐이라, 16,384 token prompt 같은 실제 규모 예제는 이것으로 돌린다.

이 단계(step05)에서 layer를 하나에서 둘로 늘렸다. layer 0의 Key·Value는 그 위치의 token과 위치만으로
정해진다. layer 1의 Key·Value는 layer 0의 attention이 앞 token을 읽은 hidden state에서 만들므로 앞에 무엇이
있었는지에 따라 달라진다. block hash에 부모 hash가 들어가야 하는 까닭이 이것이다. layer 하나로는 같은 위치의
같은 token이 언제나 같은 Key·Value를 만들어, 앞이 다른 block을 잘못 다시 써도 차이가 드러나지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mini_engine.config import ModelConfig

# 가짜 attention의 head 차원. 실제(128)보다 작게 두어 CPU에서 5000 token prompt도 금방 돈다.
FAKE_HEAD_DIM = 16
# 가짜 모델의 layer 수. 실제 Qwen3-0.6B는 28(config.json num_hidden_layers). 앞 token에 따라 KV가 달라지는
# 것을 보이려면 둘이면 된다.
FAKE_NUM_LAYERS = 2
# 위치 하나의 Key(또는 Value) 폭. layer마다 16열을 이어 붙인다.
FAKE_KV_DIM = FAKE_NUM_LAYERS * FAKE_HEAD_DIM
# 가짜 lm_head를 두 행렬로 나눌 때 가운데 차원. 실제 lm_head (1024, 151936)는 float32로 600MB가 넘는다.
FAKE_LM_HEAD_RANK = 32


@dataclass
class _AttentionWeights:
    """attention 한 층의 투영 행렬. w_q, w_k, w_v는 (1024, 16), w_o는 (16, 1024)."""

    w_q: np.ndarray
    w_k: np.ndarray
    w_v: np.ndarray
    w_o: np.ndarray

    @classmethod
    def random(
        cls, rng: np.random.Generator, d: int, r: int, scale: np.float32
    ) -> _AttentionWeights:
        """seed를 정한 rng로 한 층의 행렬을 만든다. d는 hidden 크기, r은 head 차원."""
        return cls(
            w_q=(rng.standard_normal((d, r)) * scale).astype(np.float32),  # (1024, 16)
            w_k=(rng.standard_normal((d, r)) * scale).astype(np.float32),  # (1024, 16)
            w_v=(rng.standard_normal((d, r)) * scale).astype(np.float32),  # (1024, 16)
            w_o=rng.standard_normal((r, d)).astype(np.float32),  # (16, 1024)
        )


def _attention(
    x: np.ndarray, w: _AttentionWeights, past_k: np.ndarray, past_v: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """attention 한 층. x (n, 1024)와 앞 위치의 Key·Value (p, 16)로 (다음 x, 새 Key, 새 Value)를 낸다."""
    q = x @ w.w_q  # (n, 16)
    new_k = x @ w.w_k  # (n, 16)
    new_v = x @ w.w_v  # (n, 16)
    # attention은 앞 위치들(KV cache)과 이번 위치들의 Key·Value를 모두 본다.
    k = np.concatenate([past_k, new_k], axis=0)  # (p + n, 16)
    v = np.concatenate([past_v, new_v], axis=0)  # (p + n, 16)
    scores = (q @ k.T) / FAKE_HEAD_DIM**0.5  # (n, p + n) 내적을 sqrt(head 차원)으로 나눈다
    # causal mask: 위치 i는 자기와 그 앞 위치만 본다. 뒤 위치는 -inf로 지운다.
    p, n = past_k.shape[0], x.shape[0]
    future = np.arange(p + n)[None, :] > (p + np.arange(n))[:, None]  # (n, p + n) bool
    scores = np.where(future, -np.inf, scores)
    # softmax: 가장 큰 값을 빼고 exp를 취해 넘침을 막는다.
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))  # (n, p + n)
    weights /= weights.sum(axis=1, keepdims=True)
    # residual: 입력에 attention 결과를 더한다. 실제 layer에는 MLP와 norm도 있다.
    return x + (weights @ v) @ w.w_o, new_k, new_v  # (n, 1024), (n, 16), (n, 16)


class FakeModel:
    """seed로 만든 가중치를 쓰는 attention 두 층짜리 가짜 모델.

    Args:
        config: 흉내 낼 모델의 크기. hidden_size와 vocab_size만 쓴다.
        seed: 가중치를 만드는 난수 seed.

    불변식:
        - forward의 출력 hidden states는 (입력 token 수, hidden_size)다.
        - forward가 내는 Key·Value는 (입력 token 수, 32)다. 앞 16열이 layer 0, 뒤 16열이 layer 1이다.
        - compute_logits의 출력은 (요청 수, vocab_size)다.

    예:
        >>> m = FakeModel(ModelConfig(), seed=0)
        >>> h, k, v = m.forward(np.array([785, 6722]), np.array([0, 1]), np.zeros((0, 32)), np.zeros((0, 32)))
        >>> h.shape, k.shape
        ((2, 1024), (2, 32))
    """

    def __init__(self, config: ModelConfig, seed: int = 0) -> None:
        self.config = config
        rng = np.random.default_rng(seed)
        d, r = config.hidden_size, FAKE_HEAD_DIM
        # token id와 위치를 hidden 벡터로 바꿀 때 쓰는 주파수. sin·cos 두 묶음이라 절반 길이다.
        self.freqs = rng.uniform(0.0, 1.0, size=d // 2).astype(np.float32)  # (512,)
        # layer마다 attention 투영 행렬 넷. 1/sqrt(d)로 나눠 값이 커지지 않게 한다.
        scale = np.float32(1.0 / np.sqrt(d))
        self.layers = [_AttentionWeights.random(rng, d, r, scale) for _ in range(FAKE_NUM_LAYERS)]
        # 실제: lm_head 하나 (1024, 151936). 여기서는 (1024, 32) @ (32, 151936)으로 나눠 메모리를 줄인다.
        self.lm_a = (rng.standard_normal((d, FAKE_LM_HEAD_RANK)) * scale).astype(np.float32)
        self.lm_b = rng.standard_normal((FAKE_LM_HEAD_RANK, config.vocab_size)).astype(np.float32)

    def embed(self, token_ids: np.ndarray, positions: np.ndarray) -> np.ndarray:
        """token id와 위치를 hidden 벡터로 바꾼다.

        Args:
            token_ids: (n,) 정수.
            positions: (n,) 정수. 요청 안에서 0부터 센 위치.

        Returns:
            (n, hidden_size) float32.
        """
        # 실제: 학습된 embedding 표에서 token id 행을 꺼내고, 위치는 attention 안에서 RoPE로 넣는다.
        # 여기서는 표 대신 sin·cos로 token id마다 다른 벡터를 만든다.
        tok = np.outer(token_ids, self.freqs)  # (n, 512)
        pos = np.outer(positions, self.freqs * 0.01)  # (n, 512) 위치는 더 천천히 바뀌게
        x = np.concatenate(
            [np.sin(tok) + np.sin(pos), np.cos(tok) + np.cos(pos)], axis=1
        )  # (n, 1024)
        return x.astype(np.float32)

    def forward(
        self,
        token_ids: np.ndarray,
        positions: np.ndarray,
        past_k: np.ndarray,
        past_v: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """요청 하나의 새 위치들을 계산한다.

        Args:
            token_ids: (n,) 이번 step에 계산할 token id. n >= 1.
            positions: (n,) 그 위치. past_k의 길이(이미 계산한 위치 수)부터 이어진다.
            past_k: (p, 32) 이 요청의 KV cache에 이미 적힌 Key. p = 이미 계산한 위치 수.
            past_v: (p, 32) 같은 위치의 Value.

        Returns:
            (hidden, new_k, new_v). hidden은 (n, hidden_size), new_k와 new_v는 (n, 32).
            new_k, new_v는 호출한 쪽이 KV cache에 붙여 적는다.
        """
        x = self.embed(token_ids, positions)  # (n, 1024)
        ks, vs = [], []
        for i, w in enumerate(self.layers):
            # layer i는 KV cache의 i번째 16열 묶음을 읽는다.
            cols = slice(i * FAKE_HEAD_DIM, (i + 1) * FAKE_HEAD_DIM)
            x, k, v = _attention(
                x, w, past_k[:, cols], past_v[:, cols]
            )  # (n, 1024), (n, 16), (n, 16)
            ks.append(k)
            vs.append(v)
        # layer 0의 Key·Value는 token과 위치로만 정해지고, layer 1은 layer 0이 앞 위치를 읽은 x에서 나온다.
        return (
            x,
            np.concatenate(ks, axis=1),
            np.concatenate(vs, axis=1),
        )  # (n, 1024), (n, 32), (n, 32)

    def compute_logits(self, last_hidden: np.ndarray) -> np.ndarray:
        """요청마다 마지막 위치의 hidden 한 행을 vocab 크기의 점수로 바꾼다.

        Args:
            last_hidden: (요청 수, hidden_size).

        Returns:
            (요청 수, vocab_size) float32. 행마다 다음 token 후보 151,936개의 점수.
        """
        return (last_hidden @ self.lm_a) @ self.lm_b  # (k, 32) → (k, 151936)


class NullModel:
    """계산을 건너뛰고 shape만 맞춘 값을 내는 모델. token 수만 세는 실제 규모 예제에 쓴다.

    prompt 16,384 token 같은 예제에서 scheduler가 보는 것은 token 수뿐이다.
    FakeModel로 attention을 계산하면 (8192, 16384) 같은 점수 행렬이 생겨 느리므로 이것으로 바꾼다.
    hidden, Key, Value는 모두 0이고 logits도 0이라 고르는 token id는 늘 0이다.

    Args:
        config: 흉내 낼 모델의 크기. hidden_size와 vocab_size만 쓴다.

    예:
        >>> NullModel(ModelConfig()).compute_logits(np.zeros((3, 1024))).shape
        (3, 151936)
    """

    def __init__(self, config: ModelConfig) -> None:
        self.config = config

    def forward(
        self,
        token_ids: np.ndarray,
        positions: np.ndarray,
        past_k: np.ndarray,
        past_v: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """FakeModel.forward와 같은 shape의 0 배열을 돌려준다."""
        n = token_ids.shape[0]
        hidden = np.zeros((n, self.config.hidden_size), np.float32)  # (n, 1024)
        kv = np.zeros((n, FAKE_KV_DIM), np.float32)  # (n, 32)
        return hidden, kv, kv

    def compute_logits(self, last_hidden: np.ndarray) -> np.ndarray:
        """(요청 수, vocab_size) shape의 0. 메모리를 쓰지 않게 broadcast로 만든다."""
        # broadcast_to는 값 하나를 shape만 늘려 보여 준다. 요청 100개여도 메모리를 거의 쓰지 않는다.
        return np.broadcast_to(np.float32(0.0), (last_hidden.shape[0], self.config.vocab_size))
