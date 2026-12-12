"""KV cache의 크기를 config 숫자 몇 개로 계산한다.

글 「KV cache는 메모리를 얼마나 쓸까?」의 식과 예(GPT-2, Qwen2.5-7B, OPT-13B)를 그대로 쓰고 Qwen3-0.6B를 더한다.

    token 하나의 byte = 2(Key와 Value) × layer 수 × KV head 수 × head_dim × 값 하나의 byte

논문: Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention", 2023
      (OPT-13B, token 하나 800KB의 예).
실제 구현(transformers v5.27.1): DynamicLayer가 layer마다 keys, values [B, KV head, T, head_dim]을 이어 붙인다.
  https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/cache_utils.py
줄인 것: batch 1, padding과 page 단위의 낭비, activation 메모리는 세지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass

GB = 10**9  # 글은 10^9 byte를 GB로 쓴다
GIB = 2**30


@dataclass(frozen=True)
class KVShape:
    """cache 크기를 정하는 config 값."""

    layers: int
    kv_heads: int
    head_dim: int
    bytes_per_value: int = (
        2  # BF16, FP16. cache 자료형을 따로 정하지 않으면 모델을 올린 자료형을 따른다
    )

    def values_per_token(self) -> int:
        """token 하나가 cache에 더하는 값의 수(Key와 Value 모두)."""
        return 2 * self.layers * self.kv_heads * self.head_dim

    def bytes_per_token(self) -> int:
        """token 하나가 cache에 더하는 byte."""
        return self.values_per_token() * self.bytes_per_value

    def cache_bytes(self, tokens: int, batch: int = 1) -> int:
        """요청 batch개, 길이 tokens인 cache의 byte."""
        return self.bytes_per_token() * tokens * batch


# 각 모델의 config.json 값
GPT2 = KVShape(
    layers=12, kv_heads=12, head_dim=64, bytes_per_value=4
)  # n_layer, n_head, n_embd/n_head, FP32
QWEN25_7B = KVShape(layers=28, kv_heads=4, head_dim=128)  # num_key_value_heads 4(Query head 28)
QWEN25_7B_MHA = KVShape(
    layers=28, kv_heads=28, head_dim=128
)  # 글: head마다 Key·Value를 따로 둔다면
OPT_13B = KVShape(layers=40, kv_heads=40, head_dim=128)  # hidden 5120 / heads 40, FP16
QWEN3_06B = KVShape(layers=28, kv_heads=8, head_dim=128)  # Qwen3-0.6B: Query head 16, KV head 8

QWEN25_7B_PARAMS = 7_615_616_512  # 글: Qwen2.5-7B-Instruct safetensors의 parameter 수
GPU_MEMORY_GB = 80  # 글의 가정: 80GB GPU 한 장(activation 등은 무시)


def tokens_that_fit(free_bytes: int, shape: KVShape) -> int:
    """남은 메모리에 담을 수 있는 token 수(내림)."""
    return free_bytes // shape.bytes_per_token()


def requests_that_fit(free_bytes: int, shape: KVShape, length: int) -> int:
    """길이 length인 요청을 몇 개 동시에 담을 수 있는지(내림)."""
    return free_bytes // shape.cache_bytes(length)
