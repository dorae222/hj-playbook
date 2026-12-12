"""모델 크기와 engine 설정값, 그리고 각 값의 출처.

이 파일은 숫자만 모은다. 숫자마다 어디서 왔는지(config.json의 키, vLLM 코드의 줄)를 적는다.

짝이 되는 실제 코드
- 모델 크기: Qwen/Qwen3-0.6B의 config.json
  https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json
- 기본 token budget: vLLM `EngineArgs.get_batch_defaults`
  https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/engine/arg_utils.py#L3042

실제 vLLM은 config.json을 읽어 `ModelConfig`를 만들고, 설정은 `VllmConfig` 하나로 묶는다.
여기서는 이 프로젝트가 쓰는 값만 dataclass 두 개에 담는다.
"""

from __future__ import annotations

from dataclasses import dataclass

# 1 GiB를 byte로 나타낸 값. vLLM 코드의 `GiB_bytes`와 같다.
GIB = 1 << 30

# `vllm serve`의 기본 budget을 가르는 GPU 메모리 경계(GiB). arg_utils.py 3075줄, 3086줄.
LARGE_GPU_MIN_GIB = 160
MID_GPU_MIN_GIB = 70

# 구간마다의 기본 token budget. arg_utils.py `get_batch_defaults`의 OPENAI_API_SERVER 값.
LARGE_GPU_BUDGET = 16384
MID_GPU_BUDGET = 8192
SMALL_GPU_BUDGET = 2048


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

    @property
    def kv_bytes_per_token(self) -> int:
        """token 하나가 KV cache에 차지하는 byte 수.

        Key와 Value 둘(2) × layer 수 × KV head 수 × head 차원 × 원소 byte.
        Qwen3-0.6B이면 2 × 28 × 8 × 128 × 2 = 114,688 byte(112 KiB)다.
        """
        # Key와 Value를 따로 저장하므로 2를 곱한다.
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * self.dtype_bytes


@dataclass(frozen=True)
class EngineConfig:
    """engine 하나의 설정.

    Attributes:
        max_num_batched_tokens: 한 step에 모델이 계산할 수 있는 token 수의 합(token budget).
            1 이상. 기본 2048은 `vllm serve`가 메모리 70GiB 미만 GPU와 A100에서 고르는 값이다.
        seed: 가짜 모델의 가중치를 만드는 난수 seed. 같은 seed면 같은 token이 나온다.

    예:
        >>> EngineConfig(max_num_batched_tokens=512).max_num_batched_tokens
        512
    """

    max_num_batched_tokens: int = 2048
    seed: int = 0

    def __post_init__(self) -> None:
        # budget이 0이면 어떤 요청도 진행하지 못해 step 루프가 끝나지 않는다.
        if self.max_num_batched_tokens < 1:
            raise ValueError("max_num_batched_tokens는 1 이상이어야 한다")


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
