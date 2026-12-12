"""prefill과 decode 한 번의 일을 FLOP와 byte로 세고, roofline으로 시간의 하한을 낸다.

prefill은 prompt의 token n개를 한 번에 계산해 첫 token을 낸다. decode는 앞의 KV cache c개를 읽으며
token을 하나씩 낸다. 두 일 모두 weight 전체를 HBM에서 한 번 읽는다. 다른 점은 그 읽기 한 번으로
몇 token을 계산하느냐다.

- 연산 시간 = FLOP / 초당 FLOP(GPU의 Tensor Core 최대치)
- 읽기 시간 = byte / 메모리 대역폭(HBM)
- 하한 = 둘 중 큰 쪽. FLOP/byte(산술 강도)가 GPU의 FLOPS / 대역폭(ridge)보다 크면 연산이 정하고,
  작으면 읽기가 정한다.

식은 블로그 글 「첫 token은 왜 느리고 다음 token은 왜 빠를까?」의 식을 그대로 따른다.
- prefill FLOP = 2·P_mm·n + 2·(lm_head) + L·H·2·n²·hd,   byte = 2·P + n·kv
- decode  FLOP = 2·P_mm   + 2·(lm_head) + L·H·4·(c+1)·hd, byte = 2·P + c·kv
P_mm은 행렬곱에 쓰는 parameter(embedding과 lm_head를 뺀 것), lm_head는 마지막 token 하나에만 곱한다.

짝이 되는 1차 출처
- roofline: Williams 외, "Roofline: An Insightful Visual Performance Model for Multicore Architectures"(2009)
- 실제 측정 지표: vLLM v0.34.0 `vllm/v1/metrics/stats.py`의 TTFT, inter-token latency
  https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/metrics/stats.py

실제와 다르게 줄인 것
- 실제: attention kernel은 Q·K와 softmax·V를 한 kernel에서 하고(FlashAttention), 이 식은 그 둘의 곱셈만 센다.
- 실제: RMSNorm, RoPE, SiLU 같은 원소별 연산과 kernel 실행 비용, CPU 쪽 스케줄링 시간은 세지 않는다.
- 실제: GPU는 최대 FLOPS와 최대 대역폭을 동시에 다 쓰지 못한다. 그래서 이 값은 시간의 하한이다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# BF16 한 원소의 byte 수. weight와 KV cache를 모두 BF16으로 둔다고 본다.
BF16_BYTES = 2


@dataclass(frozen=True)
class ModelShape:
    """decoder-only Transformer의 크기.

    Attributes:
        name: 표에 쓸 이름.
        params: parameter 수 P(개). embedding을 포함한다.
        layers: decoder layer 수 L.
        heads: Query head 수 H.
        kv_heads: Key·Value head 수(GQA면 heads보다 작다).
        head_dim: head 하나의 차원 hd.
        hidden: hidden 크기 D.
        vocab: vocabulary 크기 V.
        tied_embeddings: True면 embedding과 lm_head가 같은 행렬 하나다(parameter에 한 번만 센다).
    """

    name: str
    params: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    hidden: int
    vocab: int
    tied_embeddings: bool = False

    @property
    def lm_head_params(self) -> int:
        """lm_head 행렬의 원소 수 V·D."""
        return self.vocab * self.hidden

    @property
    def matmul_params(self) -> int:
        """token마다 곱하는 parameter 수 P_mm. embedding(표에서 찾기만 함)과 lm_head를 뺀다."""
        # 묶인 모델은 embedding과 lm_head가 한 행렬이라 P에서 한 번만 빼면 된다.
        copies = 1 if self.tied_embeddings else 2
        return self.params - copies * self.lm_head_params

    @property
    def weight_bytes(self) -> int:
        """weight 전체를 BF16으로 한 번 읽을 때의 byte 수 2·P."""
        return self.params * BF16_BYTES

    @property
    def kv_bytes_per_token(self) -> int:
        """token 하나의 KV cache byte 수 = 2(K와 V) × L × KVH × hd × 2(BF16)."""
        return 2 * self.layers * self.kv_heads * self.head_dim * BF16_BYTES


@dataclass(frozen=True)
class Gpu:
    """roofline에 쓰는 GPU의 두 숫자.

    Attributes:
        name: 표에 쓸 이름.
        flops: BF16 Tensor Core 최대 FLOPS(FLOP/s, sparsity를 쓰지 않는 값).
        bandwidth: HBM(또는 GDDR) 대역폭(byte/s).
    """

    name: str
    flops: float
    bandwidth: float

    @property
    def ridge(self) -> float:
        """연산과 읽기가 같은 시간이 되는 FLOP/byte. 이보다 크면 연산이 시간을 정한다."""
        return self.flops / self.bandwidth


# Qwen2.5-7B. 출처: 글의 표(Hugging Face config.json, model.safetensors.index.json의 parameter 수).
QWEN25_7B = ModelShape(
    name="Qwen2.5-7B",
    params=7_615_616_512,  # safetensors의 parameter 수 합
    layers=28,  # num_hidden_layers
    heads=28,  # num_attention_heads
    kv_heads=4,  # num_key_value_heads (GQA 7:1)
    head_dim=128,  # hidden_size / num_attention_heads
    hidden=3584,  # hidden_size
    vocab=152_064,  # vocab_size
)

# Qwen3-0.6B. 출처: Hugging Face Qwen/Qwen3-0.6B config.json(tie_word_embeddings=true).
# parameter 수는 config의 크기로 센 값이고 qwen3_param_count()가 다시 계산한다.
QWEN3_06B = ModelShape(
    name="Qwen3-0.6B",
    params=596_049_920,
    layers=28,  # num_hidden_layers
    heads=16,  # num_attention_heads
    kv_heads=8,  # num_key_value_heads
    head_dim=128,  # head_dim(hidden_size / heads가 아니다: 1024 / 16 = 64)
    hidden=1024,  # hidden_size
    vocab=151_936,  # vocab_size
    tied_embeddings=True,
)

# H100 SXM. 출처: NVIDIA H100 백서 Table 3, BF16 Tensor 989.4 TFLOPS(dense), HBM3 3352 GB/s.
H100_SXM = Gpu(name="H100 SXM", flops=989.4e12, bandwidth=3352e9)

# 24GB Ampere GPU(GeForce RTX 3090). 출처: NVIDIA GA102 백서의 RTX 3090 표,
# BF16 Tensor(FP32 누적) 71 TFLOPS(dense), GDDR6X 936 GB/s. 이 트랙의 GPU 실행 기록이 이 급의 GPU에서 나왔다.
AMPERE_24GB = Gpu(name="24GB Ampere", flops=71e12, bandwidth=936e9)


def qwen3_param_count(
    layers: int, hidden: int, heads: int, kv_heads: int, head_dim: int, ffn: int, vocab: int
) -> int:
    """Qwen3 구조의 parameter 수를 config 값으로 센다(embedding과 lm_head가 묶인 경우).

    Args:
        layers, hidden, heads, kv_heads, head_dim, ffn, vocab: config.json의 num_hidden_layers,
            hidden_size, num_attention_heads, num_key_value_heads, head_dim, intermediate_size, vocab_size.

    Returns:
        parameter 수(개).

    예) Qwen3-0.6B (28, 1024, 16, 8, 128, 3072, 151936) -> 596,049,920
    """
    q_out, kv_out = heads * head_dim, kv_heads * head_dim
    # attention: Q, K, V, O 네 행렬(bias 없음). Qwen3는 Q와 K에 head_dim 크기의 RMSNorm을 하나씩 둔다.
    attention = hidden * q_out + 2 * hidden * kv_out + q_out * hidden + 2 * head_dim
    # MLP: gate, up, down 세 행렬. layer마다 RMSNorm 둘(attention 앞, MLP 앞).
    mlp = 3 * hidden * ffn
    per_layer = attention + mlp + 2 * hidden
    # embedding 하나(lm_head와 같은 행렬) + 마지막 RMSNorm.
    return layers * per_layer + vocab * hidden + hidden


@dataclass(frozen=True)
class Cost:
    """한 번의 forward가 하는 일.

    Attributes:
        flop: 곱셈과 덧셈을 각각 1로 센 연산 수(FLOP).
        bytes: HBM에서 읽는 byte 수(weight + KV cache).
    """

    flop: float
    bytes: float

    @property
    def intensity(self) -> float:
        """산술 강도 FLOP/byte."""
        return self.flop / self.bytes

    def compute_ms(self, gpu: Gpu) -> float:
        """연산만 볼 때의 시간(ms)."""
        return self.flop / gpu.flops * 1e3

    def memory_ms(self, gpu: Gpu) -> float:
        """읽기만 볼 때의 시간(ms)."""
        return self.bytes / gpu.bandwidth * 1e3

    def bound_ms(self, gpu: Gpu) -> float:
        """roofline 하한(ms) = max(연산 시간, 읽기 시간)."""
        return max(self.compute_ms(gpu), self.memory_ms(gpu))


def prefill_cost(m: ModelShape, n: int) -> Cost:
    """prompt token n개를 한 번에 계산하는 prefill 한 번의 일.

    Args:
        m: 모델 크기.
        n: prompt token 수(1 이상).

    Returns:
        Cost. FLOP = 2·P_mm·n + 2·V·D + L·H·2·n²·hd, byte = 2·P + n·kv.

    attention은 causal이라 Q·K와 softmax·V가 각각 약 n²/2 쌍이다. 두 곱을 합쳐 2·(n²/2)·hd 곱셈,
    곱셈과 덧셈을 2로 세어 L·H·2·n²·hd다.
    """
    linear = 2 * m.matmul_params * n  # token n개 × parameter마다 곱 1, 합 1
    lm_head = 2 * m.lm_head_params  # 첫 token을 고를 마지막 위치 하나에만 곱한다
    attention = m.layers * m.heads * 2 * n * n * m.head_dim
    # 읽기: weight 전체 한 번 + 이번에 쓴 KV n개(쓰기도 같은 양으로 센다).
    read = m.weight_bytes + n * m.kv_bytes_per_token
    return Cost(flop=linear + lm_head + attention, bytes=read)


def decode_cost(m: ModelShape, context: int) -> Cost:
    """앞에 KV가 context개 쌓인 상태에서 token 하나를 내는 decode 한 번의 일.

    Args:
        m: 모델 크기.
        context: 이미 KV cache에 있는 token 수 c(0 이상).

    Returns:
        Cost. FLOP = 2·P_mm + 2·V·D + L·H·4·(c+1)·hd, byte = 2·P + c·kv.

    새 token의 Query 하나가 Key c+1개(자기 포함)와 곱하고 Value c+1개를 더한다. 그래서 2·(c+1)·hd
    곱셈, 곱셈과 덧셈을 2로 세어 4·(c+1)·hd다.
    """
    linear = 2 * m.matmul_params  # token 하나 × parameter마다 곱 1, 합 1
    lm_head = 2 * m.lm_head_params
    attention = m.layers * m.heads * 4 * (context + 1) * m.head_dim
    # 읽기: weight 전체 한 번 + 앞의 KV c개 전부. 계산은 token 하나뿐인데 읽기는 prefill과 같다.
    read = m.weight_bytes + context * m.kv_bytes_per_token
    return Cost(flop=linear + lm_head + attention, bytes=read)


def crossover_tokens(m: ModelShape, gpu: Gpu, limit: int = 1 << 16) -> int:
    """prefill이 처음으로 연산에 묶이는(compute-bound) prompt 길이(token).

    Args:
        m: 모델 크기.
        gpu: GPU.
        limit: 찾을 길이의 위 끝.

    Returns:
        연산 시간 >= 읽기 시간이 되는 가장 작은 n. 이보다 짧으면 weight 읽기가 시간을 정한다.

    예) Qwen2.5-7B, H100 SXM -> 344
    """
    # prefill의 두 시간은 n에 대해 늘기만 하고, 연산 쪽이 더 빨리 는다. 그래서 이분 탐색으로 경계를 찾는다.
    lo, hi = 1, limit
    while lo < hi:
        mid = (lo + hi) // 2
        cost = prefill_cost(m, mid)
        if cost.compute_ms(gpu) >= cost.memory_ms(gpu):
            hi = mid  # mid는 이미 연산에 묶인다: 답은 mid 이하
        else:
            lo = mid + 1  # mid는 아직 읽기에 묶인다: 답은 mid보다 크다
    return lo


def requests_to_match_weights(m: ModelShape, context: int) -> int:
    """KV cache 읽기가 weight 읽기보다 커지려면 길이 context인 요청이 몇 개 batch에 있어야 하나.

    Args:
        m: 모델 크기.
        context: 요청 하나의 KV 길이(token).

    Returns:
        요청 수 k(정수). k·context·kv > 2·P가 되는 가장 작은 k.

    예) Qwen2.5-7B, 8192 token -> 33
    """
    per_request = context * m.kv_bytes_per_token
    return math.floor(m.weight_bytes / per_request) + 1


@dataclass(frozen=True)
class Measured:
    """prompt 길이 하나에서 잰 TTFT와 TPOT(ms)."""

    prompt: int
    ttft_ms: float
    tpot_ms: float

    @property
    def ratio(self) -> float:
        """첫 token이 다음 token 하나보다 몇 배 늦은가."""
        return self.ttft_ms / self.tpot_ms

    @property
    def prefill_ms_per_token(self) -> float:
        """prefill이 prompt token 하나에 쓴 시간(ms)."""
        return self.ttft_ms / self.prompt


# 글의 측정표: OPT-125M, float32, CPU, 요청 하나, prompt마다 32 token 생성.
# 잰 값이라 이 저장소에서 다시 만들 수 없다. 표를 그대로 옮겨 비율 계산만 확인한다.
OPT125M_CPU_MEASURED = (
    Measured(16, 36.0, 6.9),
    Measured(128, 38.7, 7.9),
    Measured(512, 94.7, 9.1),
    Measured(1024, 169.6, 11.2),
)


@dataclass(frozen=True)
class ToyExample:
    """글의 첫 예: token 4개, 차원 4, W_Q·W_K·W_V 세 행렬(4×4)을 BF16으로 둔다."""

    tokens: int = 4
    dim: int = 4
    matrices: int = 3  # W_Q, W_K, W_V

    @property
    def weight_values(self) -> int:
        """weight 원소 수 = 3 × 4 × 4 = 48."""
        return self.matrices * self.dim * self.dim

    def prefill(self) -> Cost:
        """token 4개를 한 번에 세 행렬과 곱한다: 4 × 48 × 2 = 384 FLOP, weight 96 byte."""
        flop = 2 * self.tokens * self.weight_values
        return Cost(flop=flop, bytes=self.weight_values * BF16_BYTES)

    def decode(self) -> Cost:
        """token 1개만 곱한다: 48 × 2 = 96 FLOP. weight는 똑같이 96 byte를 읽는다."""
        return Cost(flop=2 * self.weight_values, bytes=self.weight_values * BF16_BYTES)

    def decode_kv_bytes(self) -> int:
        """decode가 따로 읽는 앞 token 4개의 K와 V: 4 × 2 × 4 × 2 byte = 64 byte."""
        return self.tokens * 2 * self.dim * BF16_BYTES
