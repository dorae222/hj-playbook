"""모델 크기와 engine 설정값, 그리고 각 값의 출처.

이 파일은 숫자만 모은다. 숫자마다 어디서 왔는지(config.json의 키, vLLM 코드의 줄)를 적는다.

짝이 되는 실제 코드
- 모델 크기: Qwen/Qwen3-0.6B의 config.json
  https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json
- 기본 token budget: vLLM `EngineArgs.get_batch_defaults`
  https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/engine/arg_utils.py#L3042
- 기본 block 크기: vLLM `CacheConfig.DEFAULT_BLOCK_SIZE`
  https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/config/cache.py#L188
- prefix caching 기본값: vLLM `CacheConfig.enable_prefix_caching`
  https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/config/cache.py#L274
- prefix caching hash 방식: vLLM `CacheConfig.prefix_caching_hash_algo`
  https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/config/cache.py#L276

실제 vLLM은 config.json을 읽어 `ModelConfig`를 만들고, 설정은 `VllmConfig` 하나로 묶는다.
여기서는 이 프로젝트가 쓰는 값만 dataclass 두 개에 담는다. 앞 단계(step04)에서 prefix caching 켬/끔과
모델의 최대 길이를, step05에서 block hash 방식(`prefix_caching_hash_algo`)을 더했다. 이 단계(step06)에서는
prefix를 무엇으로 찾을지(`prefix_cache`: vLLM식 block hash 또는 SGLang식 radix tree)를 더했다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from mini_engine.kv_cache_utils import DEFAULT_HASH_ALGO, HashAlgo

# prefix를 찾는 방법. "hash"는 vLLM식 block hash 표, "radix"는 SGLang식 radix tree.
PrefixCacheKind = Literal["hash", "radix"]
# 앞 단계와 같은 동작을 기본으로 둔다. 출처: 이 프로젝트의 선택(vLLM이 뼈대이므로).
DEFAULT_PREFIX_CACHE: PrefixCacheKind = "hash"

# 1 GiB를 byte로 나타낸 값. vLLM 코드의 `GiB_bytes`와 같다.
GIB = 1 << 30

# `vllm serve`의 기본 budget을 가르는 GPU 메모리 경계(GiB). arg_utils.py 3075줄, 3086줄.
LARGE_GPU_MIN_GIB = 160
MID_GPU_MIN_GIB = 70

# 구간마다의 기본 token budget. arg_utils.py `get_batch_defaults`의 OPENAI_API_SERVER 값.
LARGE_GPU_BUDGET = 16384
MID_GPU_BUDGET = 8192
SMALL_GPU_BUDGET = 2048

# running 요청 수의 기본 상한. budget이 8192 이상인 구간은 1024, 나머지는 256(arg_utils.py 3083, 3097, 3107줄).
LARGE_MAX_NUM_SEQS = 1024
SMALL_MAX_NUM_SEQS = 256

# block 하나에 들어가는 token 수의 기본값. config/cache.py 188줄 `DEFAULT_BLOCK_SIZE: ClassVar[int] = 64`.
# 실제: attention backend가 64를 받지 못하거나 다른 크기를 원하면 그 크기로 바뀐다.
DEFAULT_BLOCK_SIZE = 64
# KV cache block 수의 기본값. 실제 vLLM은 GPU 메모리를 재어 정하므로 고정된 기본값이 없다.
# 여기서는 기본 block 크기 64에서 token 65,536개가 들어가도록 넉넉히 1024로 둔다.
DEFAULT_NUM_GPU_BLOCKS = 1024


@dataclass(frozen=True)
class ModelConfig:
    """가짜 모델이 흉내 낼 실제 모델(Qwen3-0.6B)의 크기.

    Attributes:
        hidden_size: hidden state 한 행의 원소 수. config.json `hidden_size` = 1024.
        num_layers: transformer layer 수. config.json `num_hidden_layers` = 28.
        num_kv_heads: Key·Value head 수. config.json `num_key_value_heads` = 8.
        head_dim: head 하나의 차원. config.json `head_dim` = 128.
        vocab_size: logits 한 행의 원소 수. config.json `vocab_size` = 151936.
        dtype_bytes: 원소 하나의 byte 수. config.json `torch_dtype` = bfloat16 → 2 byte.
        max_position_embeddings: 요청 하나의 최대 token 수. config.json `max_position_embeddings` = 40960.

    불변식: 모든 값은 양의 정수다.

    예:
        >>> ModelConfig().kv_bytes_per_token
        114688
    """

    hidden_size: int = 1024
    num_layers: int = 28
    num_kv_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 151936
    dtype_bytes: int = 2
    max_position_embeddings: int = 40960

    @property
    def kv_bytes_per_token(self) -> int:
        """token 하나가 KV cache에 차지하는 byte 수.

        Key와 Value 둘(2) × layer 수 × KV head 수 × head 차원 × 원소 byte.
        Qwen3-0.6B이면 2 × 28 × 8 × 128 × 2 = 114,688 byte(112 KiB)다.
        """
        # Key와 Value를 따로 저장하므로 2를 곱한다.
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * self.dtype_bytes

    def kv_bytes(self, num_tokens: int) -> int:
        """token num_tokens개의 KV cache byte 수. 예: 17,383 token → 1,993,621,504 byte(1.86 GiB)."""
        return num_tokens * self.kv_bytes_per_token

    def kv_bytes_per_block(self, block_size: int) -> int:
        """block 하나의 KV cache byte 수(모든 layer 합). 예: block 64 token → 7,340,032 byte(7 MiB)."""
        return self.kv_bytes(block_size)

    def num_blocks_in(self, memory_bytes: int, block_size: int) -> int:
        """KV cache에 memory_bytes를 쓸 때 들어가는 block 수(내림). 예: 10 GiB, block 64 → 1,462."""
        # 남는 byte는 block 하나를 채우지 못하므로 버린다.
        return memory_bytes // self.kv_bytes_per_block(block_size)


@dataclass(frozen=True)
class EngineConfig:
    """engine 하나의 설정.

    Attributes:
        max_num_batched_tokens: 한 step에 모델이 계산할 수 있는 token 수의 합(token budget).
            1 이상. 기본 2048은 `vllm serve`가 메모리 70GiB 미만 GPU와 A100에서 고르는 값이다.
        max_num_seqs: running 목록에 함께 둘 수 있는 요청 수의 상한. 1 이상.
            기본 256은 2048과 같은 GPU 구간의 `vllm serve` 기본값이다(arg_utils.py 3107줄).
        enable_chunked_prefill: True면 prompt가 남은 budget보다 길 때 앞부분만 받는다(chunked prefill).
            False면 그 요청을 이번 step에 받지 않고 waiting 보기를 멈춘다. `vllm serve` 기본은 True.
        long_prefill_token_threshold: 0보다 크면 요청 하나가 한 step에 받는 token 수의 상한.
            chunked prefill이 켜져 있고 요청이 둘 이상일 때만 쓴다. 기본 0(끔).
        block_size: block 하나에 들어가는 token 수. 1 이상. 기본 64(vLLM의 기본값).
        num_gpu_blocks: KV cache 전체의 block 수. null block(0번)을 포함해 2 이상. 기본 1024.
            실제 vLLM은 모델을 올리고 남은 GPU 메모리를 block 하나의 byte 수로 나눠 정한다.
        enable_prefix_caching: 꽉 찬 block의 내용을 hash로 기억해 다른 요청이 다시 쓰게 할지.
            기본 True(config/cache.py 274줄).
        prefix_caching_hash_algo: block hash 방식. 기본 "sha256"(config/cache.py 276줄, v0.11부터).
            "tokens_only"는 부모 hash를 넣지 않으면 무엇이 틀리는지 보이는 비교용이다.
        prefix_cache: prefix를 찾는 방법. "hash"(기본, vLLM식) 또는 "radix"(SGLang식). "radix"면
            block_size가 SGLang의 page 크기가 된다. SGLang 기본 page 크기는 1이다.
        seed: 가짜 모델의 가중치를 만드는 난수 seed. 같은 seed면 같은 token이 나온다.
        run_model: False면 모델 계산을 건너뛰고 token 수만 센다. 실제 규모(prompt 16,384 token 같은)를
            빠르게 돌릴 때 쓴다. 나오는 token id는 모두 0이다.

    예:
        >>> EngineConfig(max_num_batched_tokens=8, long_prefill_token_threshold=4).max_num_seqs
        256
    """

    max_num_batched_tokens: int = 2048
    max_num_seqs: int = 256
    enable_chunked_prefill: bool = True
    long_prefill_token_threshold: int = 0
    block_size: int = DEFAULT_BLOCK_SIZE
    num_gpu_blocks: int = DEFAULT_NUM_GPU_BLOCKS
    enable_prefix_caching: bool = True
    prefix_caching_hash_algo: HashAlgo = DEFAULT_HASH_ALGO
    prefix_cache: PrefixCacheKind = DEFAULT_PREFIX_CACHE
    seed: int = 0
    run_model: bool = True

    def __post_init__(self) -> None:
        # budget이 0이면 어떤 요청도 진행하지 못해 step 루프가 끝나지 않는다.
        if self.max_num_batched_tokens < 1:
            raise ValueError("max_num_batched_tokens는 1 이상이어야 한다")
        if self.max_num_seqs < 1:
            raise ValueError("max_num_seqs는 1 이상이어야 한다")
        if self.long_prefill_token_threshold < 0:
            raise ValueError("long_prefill_token_threshold는 0 이상이어야 한다")
        # 크기가 0이면 어떤 token도 KV cache에 적을 수 없다.
        if self.block_size < 1:
            raise ValueError("block_size는 1 이상이어야 한다")
        # 0번은 null block이라 요청에게 줄 block이 하나라도 남으려면 2개 이상이어야 한다.
        if self.num_gpu_blocks < 2:
            raise ValueError("num_gpu_blocks는 2 이상이어야 한다")
        if self.prefix_cache not in ("hash", "radix"):
            raise ValueError('prefix_cache는 "hash"나 "radix"여야 한다')
        # 실제: chunked prefill을 끄면 max_num_batched_tokens >= max_model_len이어야 설정이 통과한다
        # (config/scheduler.py `verify_max_model_len`). 가장 긴 prompt도 한 step에 통째로 들어가야 하기 때문이다.
        # 여기서는 규칙만 보이려고 작은 budget에서도 끌 수 있게 그 검사를 뺐다.


def default_token_budget(device_memory_gib: float, device_name: str) -> int:
    """`vllm serve`(OpenAI API server)가 GPU에 따라 고르는 기본 token budget.

    Args:
        device_memory_gib: GPU 한 장의 메모리, GiB 단위. 0 이상.
        device_name: GPU 이름. 대소문자는 가리지 않는다(예: "NVIDIA A100-SXM4-80GB").

    Returns:
        2048, 8192, 16384 가운데 하나.

    예:
        >>> default_token_budget(80, "NVIDIA H100 80GB HBM3")
        8192
        >>> default_token_budget(80, "NVIDIA A100-SXM4-80GB")
        2048
    """
    name = device_name.lower()
    # arg_utils.py 3075줄: 160GiB 이상(B200, B300 같은 GPU)은 가장 큰 값.
    if device_memory_gib >= LARGE_GPU_MIN_GIB:
        return LARGE_GPU_BUDGET
    # arg_utils.py 3086줄: 70GiB 이상이어도 A100은 빼고 8192를 준다.
    # 주석에 따르면 A100에서 budget을 키우면 처리량이 떨어졌다(vLLM PR #17885).
    # 실제: GB10(compute capability 12.1)도 작은 쪽으로 둔다. 여기서는 그 확인을 뺐다.
    if device_memory_gib >= MID_GPU_MIN_GIB and "a100" not in name:
        return MID_GPU_BUDGET
    # 나머지 GPU는 2048.
    return SMALL_GPU_BUDGET


def default_max_num_seqs(device_memory_gib: float, device_name: str) -> int:
    """`vllm serve`가 GPU에 따라 고르는 running 요청 수의 기본 상한.

    Args:
        device_memory_gib: GPU 한 장의 메모리, GiB 단위.
        device_name: GPU 이름.

    Returns:
        256 또는 1024. budget이 8192 이상인 구간(H100, 160GiB 이상)은 1024, 나머지는 256.

    예:
        >>> default_max_num_seqs(24, "NVIDIA GeForce RTX 3090")
        256
    """
    # arg_utils.py `get_batch_defaults`: budget과 같은 구간 나눔을 쓴다.
    budget = default_token_budget(device_memory_gib, device_name)
    return LARGE_MAX_NUM_SEQS if budget >= MID_GPU_BUDGET else SMALL_MAX_NUM_SEQS
