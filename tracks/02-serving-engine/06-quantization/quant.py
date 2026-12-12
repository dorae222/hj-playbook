"""weight와 KV cache 양자화: FP8 E4M3 per-tensor, AWQ/GPTQ식 group INT4, 크기 계산.

- FP8 E4M3: 부호 1 bit, 지수 4 bit, 가수 3 bit. 가장 큰 값 448, 가장 작은 normal 2^-6,
  가장 작은 subnormal 2^-9. per-tensor scale = max|x| / 448로 값의 범위를 448에 맞춘다.
- group INT4(비대칭): input 방향 g개마다, 출력 열마다 scale과 zero를 하나씩 둔다.
  q = clamp(round(w / scale) + zero, 0, 15), 복원 w' = (q - zero) × scale.
- AWQ checkpoint는 int32 하나에 한 행의 출력 8개를 섞은 순서(REVERSE)로 담는다. vLLM은 읽은 뒤
  GPTQ처럼 한 열의 input 8개를 순서대로 담은 배치(standard)로 다시 묶는다.

짝이 되는 실제 코드와 출처
- OCP 8-bit Floating Point Specification(OFP8) rev 1.0: E4M3의 최댓값 448, subnormal
- vLLM v0.34.0 `QuantFP8.forward_native`(per-tensor scale), `auto_awq.py`의 REVERSE 상수(78행)와
  `_convert_awq_to_standard_format()`(94~173행)
  https://github.com/vllm-project/vllm/tree/v0.34.0/vllm/model_executor/layers/quantization
- `vllm/v1/kv_cache_interface.py` AttentionSpec.page_size_bytes(KV block 크기)
- GPU 기록의 메모리 줄: vLLM v0.34.0 `vllm/v1/worker/gpu_worker.py`(Available KV cache memory,
  Actual usage), `vllm/v1/worker/extensible_kv_cache.py`(Memory after warmup, Extended KV cache)
  https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu_worker.py
- Lin 외, "AWQ"(MLSys 2024), Frantar 외, "GPTQ"(ICLR 2023): group 단위 4-bit weight 양자화

실제와 다르게 줄인 것
- 실제: torch.float8_e4m3fn으로 바꾼다. 여기서는 numpy로 같은 반올림(가장 가까운 값, 반이면 짝수)을 흉내 낸다.
- 실제: AWQ와 GPTQ는 activation 통계나 Hessian으로 scale을 고른다. 여기서는 min/max로만 정한다.
- 실제: KV cache의 FP8 scale은 checkpoint의 k_scale, v_scale이고 없으면 1.0이다. 여기서는 인자로 받는다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

E4M3_MAX = 448.0  # OFP8 E4M3의 가장 큰 유한 값
E4M3_MIN_NORMAL_EXP = -6  # 가장 작은 normal = 2^-6 = 0.015625
E4M3_MANTISSA_BITS = 3  # 가수 3 bit: 지수 구간 하나를 8칸으로 나눈다
E4M3_MIN_SUBNORMAL = 2.0**-9  # 가장 작은 subnormal = 2^-6 / 8


def to_e4m3(x: np.ndarray) -> np.ndarray:
    """실수 배열을 가장 가까운 E4M3 값으로 반올림한다(반이면 짝수, 448을 넘으면 448로 자른다).

    Args:
        x: 이미 scale로 나눈 값. shape 아무거나.

    Returns:
        같은 shape의 float64 배열. 값은 모두 E4M3로 나타낼 수 있는 수다.

    예) to_e4m3([265.01, -195.61, 410.14, 50.48]) -> [256, -192, 416, 52]
    """
    x = np.asarray(x, dtype=np.float64)
    a = np.minimum(np.abs(x), E4M3_MAX)
    # 지수 구간: |x| ∈ [2^e, 2^(e+1)). normal 아래는 subnormal이라 칸 간격이 2^-9로 고정된다.
    with np.errstate(divide="ignore"):
        e = np.floor(np.log2(np.where(a > 0, a, 1.0)))
    e = np.maximum(e, E4M3_MIN_NORMAL_EXP)
    step = 2.0 ** (e - E4M3_MANTISSA_BITS)  # 구간 안의 칸 간격
    # np.round는 반이면 짝수로 간다(torch와 같은 규칙).
    q = np.round(a / step) * step
    return np.sign(x) * np.minimum(q, E4M3_MAX)


@dataclass(frozen=True)
class Fp8Result:
    """FP8 양자화 한 번의 결과.

    Attributes:
        scale: 쓴 scale.
        codes: E4M3 값(x / scale을 반올림한 것).
        restored: codes × scale.
        clipped: |x / scale| > 448이라 잘린 개수.
        subnormal: 0이 아니면서 |x / scale| < 2^-6인 개수.
        zeroed: 0이 아니었는데 0이 된 개수.
        max_rel_err: max |x - restored| / |x| (0인 원소는 뺀다).
    """

    scale: float
    codes: np.ndarray
    restored: np.ndarray
    clipped: int
    subnormal: int
    zeroed: int
    max_rel_err: float


def fp8_quant(x: np.ndarray, scale: float | None = None) -> Fp8Result:
    """per-tensor FP8 양자화. scale이 None이면 max|x| / 448(vLLM의 동적 per-tensor scale)."""
    x = np.asarray(x, dtype=np.float64)
    s = float(np.abs(x).max() / E4M3_MAX) if scale is None else scale
    y = x / s
    codes = to_e4m3(y)
    restored = codes * s
    nz = x != 0
    return Fp8Result(
        scale=s,
        codes=codes,
        restored=restored,
        clipped=int((np.abs(y) > E4M3_MAX).sum()),
        subnormal=int((nz & (np.abs(y) < 2.0**E4M3_MIN_NORMAL_EXP)).sum()),
        zeroed=int((nz & (codes == 0)).sum()),
        max_rel_err=float((np.abs(x - restored)[nz] / np.abs(x[nz])).max()),
    )


# 글의 4 × 4 weight. 출처: 「--quantization awq_marlin을 주면 Marlin kernel로 갈까?」 시리즈의 FP8 절.
W_FP8 = np.array(
    [
        [0.42, -0.31, 0.65, 0.08],
        [-0.17, 0.53, -0.28, -0.05],
        [0.71, 0.12, -0.44, 0.03],
        [-0.36, -0.58, 0.21, -0.09],
    ]
)

# ---------------------------------------------------------------- group INT4와 AWQ 묶기

BITS = 4
PACK = 32 // BITS  # int32 하나에 4-bit 값 8개
REVERSE = [0, 4, 1, 5, 2, 6, 3, 7]  # AWQ에서 열 j가 앉는 slot. vLLM auto_awq.py 78행
SHIFTS = np.arange(0, 32, BITS, dtype=np.uint32)  # slot k의 bit 위치 4k

# 글의 8 × 8 weight: torch.manual_seed(0); torch.round(torch.randn(8, 8) * 0.5, decimals=2).
# 저장소가 torch 없이 돌도록 값을 그대로 옮겨 적었다. 배치는 (input K, output N)이다.
W_INT4 = np.array(
    [
        [-0.56, -0.58, -0.13, -0.22, 0.42, 0.35, -0.16, -1.06],
        [0.16, -0.63, 0.17, 0.15, 0.06, 0.62, 0.56, -0.12],
        [-0.68, -0.85, 0.28, 0.40, 0.30, -0.78, -0.17, 0.93],
        [0.38, -0.29, -0.09, 0.09, 0.69, 0.79, 0.47, -0.42],
        [-0.31, 0.02, -0.25, 0.12, 0.22, 0.06, 0.32, 0.22],
        [-0.05, 0.40, -0.14, 0.03, 0.26, 1.15, -0.73, -0.79],
        [-0.34, 0.44, 0.53, 0.09, -0.12, -0.20, 0.27, -0.20],
        [-0.22, 0.37, 0.76, 1.71, -0.77, -0.62, 0.91, -0.28],
    ],
    dtype=np.float32,
)


@dataclass(frozen=True)
class GroupQuant:
    """group INT4 양자화 결과. q는 (K, N), scales와 zeros는 (K/G, N)이다."""

    q: np.ndarray
    scales: np.ndarray
    zeros: np.ndarray
    group: int

    def dequant(self) -> np.ndarray:
        """w' = (q - zero) × scale, shape (K, N)."""
        k, n = self.q.shape
        qg = self.q.reshape(k // self.group, self.group, n).astype(np.float32)
        return ((qg - self.zeros[:, None]) * self.scales[:, None]).reshape(k, n)


def group_quant(w: np.ndarray, group: int) -> GroupQuant:
    """input 방향 group개마다 비대칭 4-bit 양자화. 범위에 0을 넣어 0이 정확히 표현되게 한다.

    float32로 계산한다(글의 torch 코드와 반올림이 같아야 q가 같다).
    예) group_quant(W_INT4, 4).q[:, 0] -> [2, 12, 0, 15, 1, 13, 0, 5]
    """
    k, n = w.shape
    wg = w.astype(np.float32).reshape(k // group, group, n)  # (K/G, G, N)
    wmin = np.minimum(wg.min(axis=1), 0)  # 0을 범위에 넣는다
    wmax = np.maximum(wg.max(axis=1), 0)
    scales = ((wmax - wmin) / np.float32(2**BITS - 1)).astype(np.float32)
    zeros = np.round(-wmin / scales)
    q = np.clip(np.round(wg / scales[:, None]) + zeros[:, None], 0, 2**BITS - 1)
    return GroupQuant(q.reshape(k, n).astype(np.uint32), scales, zeros, group)


def pack_awq(codes: np.ndarray) -> np.ndarray:
    """(R, N) 4-bit 값을 AWQ 배치 (R, N/8) uint32로 묶는다. 열 j는 slot REVERSE[j]에 앉는다."""
    c = codes.astype(np.uint32).reshape(codes.shape[0], -1, PACK)  # (R, N/8, 8)
    return (c << SHIFTS[REVERSE]).sum(axis=-1, dtype=np.uint32)


def awq_to_standard(qw: np.ndarray) -> np.ndarray:
    """AWQ qweight (K, N/8)를 standard 배치 (K/8, N)로 다시 묶는다(vLLM 변환의 qweight 부분)."""
    unpacked = (qw[:, :, None] >> SHIFTS) & 0xF  # (K, N/8, 8), slot 순서
    unpacked = unpacked[:, :, REVERSE].reshape(qw.shape[0], -1)  # (K, N), 열 순서로 되돌림
    unpacked = unpacked.reshape(-1, PACK, unpacked.shape[1])  # (K/8, 8, N)
    return (unpacked << SHIFTS[None, :, None]).sum(axis=1, dtype=np.uint32)


def unpack_standard(std: np.ndarray) -> np.ndarray:
    """standard qweight (K/8, N)를 풀어 (K, N) 4-bit 값으로 되돌린다."""
    k8, n = std.shape
    return ((std[:, None, :] >> SHIFTS[None, :, None]) & 0xF).reshape(k8 * PACK, n)


def slots(word: int) -> list[int]:
    """int32 하나에 든 4-bit 값 8개(slot 0..7)."""
    return [(int(word) >> int(s)) & 0xF for s in SHIFTS]


# ---------------------------------------------------------------- 크기 계산


@dataclass(frozen=True)
class LinearSize:
    """Linear 하나(K × N)를 담는 byte 수."""

    name: str
    total_bytes: int
    numel: int

    @property
    def bits_per_weight(self) -> float:
        """weight 하나에 드는 bit(scale과 zero 포함)."""
        return 8 * self.total_bytes / self.numel


def linear_sizes(k: int, n: int, group: int) -> dict[str, LinearSize]:
    """BF16, AWQ 4-bit, FP8 per-tensor로 담을 때의 크기.

    AWQ: qweight (K, N/8) int32 + qzeros (K/G, N/8) int32 + scales (K/G, N) fp16.
    FP8: weight 1 byte + per-tensor scale fp32 4 byte.
    예) linear_sizes(4096, 4096, 128)["awq"].total_bytes -> 8,716,288
    """
    numel = k * n
    awq = k * (n // 8) * 4 + (k // group) * (n // 8) * 4 + (k // group) * n * 2
    return {
        "bf16": LinearSize("bf16", numel * 2, numel),
        "awq": LinearSize("awq", awq, numel),
        "fp8": LinearSize("fp8", numel + 4, numel),
    }


def int4_bits_per_weight(group: int) -> float:
    """4-bit + (fp16 scale 16 bit + 4-bit zero) / g = 4 + 20/g."""
    return BITS + 20 / group


def kv_block_bytes(kv_heads: int, block_tokens: int, head_dims: int, dtype_bytes: int) -> int:
    """attention layer 하나의 KV block byte 수 = KV head × block token 수 × (K+V head 크기) × dtype.

    head_dims는 Key head 크기와 Value head 크기의 합이다(예: 128 + 128 = 256).
    """
    return kv_heads * block_tokens * head_dims * dtype_bytes


def kv_bytes_per_token(layers: int, kv_heads: int, head_dim: int, dtype_bytes: int) -> int:
    """token 하나의 KV byte 수 = 2(K, V) × layer × KV head × head_dim × dtype."""
    return 2 * layers * kv_heads * head_dim * dtype_bytes


def kv_tokens_that_fit(free_bytes: float, per_token: int) -> int:
    """KV에 남은 메모리에 담을 수 있는 token 수(내림)."""
    return int(free_bytes // per_token)


# 「Ampere GPU에서 FP8 KV cache를 켜면 무엇이 달라질까?」의 7B 모델 예.
# 출처: Qwen2.5-7B-Instruct config.json(layer 28, KV head 4, head_dim 128)과
# model.safetensors.index.json의 metadata.total_size.
QWEN7B_LAYERS = 28
QWEN7B_KV_HEADS = 4
QWEN7B_HEAD_DIM = 128
QWEN7B_WEIGHT_BYTES = 15_231_233_024
GPU_BYTES_24GB = 24 * 10**9  # 글은 십진 GB로 센다
DEFAULT_GPU_UTIL = 0.92  # vLLM v0.32.0의 gpu_memory_utilization 기본값(글 기준)
REQUEST_TOKENS_32K = 32_768  # max_position_embeddings


def kv_room_upper_bound(gpu_bytes: int, util: float, weight_bytes: int) -> float:
    """KV에 쓸 수 있는 메모리의 상한 = GPU × util - weight.

    실제: vLLM은 activation과 CUDA graph가 쓰는 메모리도 빼므로 이보다 작다.
    예) kv_room_upper_bound(24e9, 0.92, 15_231_233_024) -> 6,848,766,976 (6.85 GB)
    """
    return gpu_bytes * util - weight_bytes


# ---------------------------------------------------------------- GPU 기록 읽기

# GPU 기록(logs/l06-*)에 쓴 Qwen3-0.6B. 출처: Qwen/Qwen3-0.6B config.json
# (num_hidden_layers 28, num_key_value_heads 8, head_dim 128).
QWEN3_06B_LAYERS = 28
QWEN3_06B_KV_HEADS = 8
QWEN3_06B_HEAD_DIM = 128
QWEN3_06B_HIDDEN = 1024  # hidden_size
QWEN3_06B_INTERMEDIATE = 3072  # intermediate_size
QWEN3_06B_HEADS = 16  # num_attention_heads
QWEN3_06B_VOCAB = 151_936  # vocab_size. tie_word_embeddings가 true라 lm_head는 embedding과 같다
GPU_BLOCK_TOKENS = 64  # vLLM v0.34.0이 이 GPU에서 고른 block 크기(54,784 token / 856 block)
GIB = 2**30

# 서버 로그에서 읽을 줄. 왼쪽은 필드 이름, 오른쪽은 값 하나를 잡는 정규식이다.
_LOG_FIELDS = {
    "load_gib": r"Model loading took ([\d.]+) GiB",
    "estimate_gib": r"Available KV cache memory: ([\d.]+) GiB",
    "graph_gib": r"Graph capturing finished in \d+ secs, took ([\d.]+) GiB",
    "free_after_warmup_gib": r"Memory after warmup: ([\d.]+) GiB free",
    "blocks": r"Extended KV cache to (\d+) blocks",
    "kv_gib": r"Extended KV cache to \d+ blocks \(([\d.]+) GiB\)",
    "kv_tokens": r"GPU KV cache size: ([\d,]+) tokens",
    "concurrency": r"Maximum concurrency for [\d,]+ tokens per request: ([\d.]+)x",
}


@dataclass(frozen=True)
class ServerMemory:
    """vLLM 서버가 띄울 때 남긴 메모리 줄을 모은 것. 단위는 GiB, token, block."""

    load_gib: float  # weight를 올린 뒤 늘어난 메모리
    estimate_gib: float  # warmup 전에 어림한 KV 자리(최종 값이 아니다)
    graph_gib: float  # CUDA graph를 잡는 데 든 메모리
    free_after_warmup_gib: float  # warmup을 마친 뒤 GPU에 남은 메모리
    blocks: int  # 최종 KV block 수
    kv_gib: float  # 최종 KV cache 크기
    kv_tokens: int  # 최종 KV에 들어가는 token 수 = blocks × block 크기
    concurrency: float  # max_model_len 요청을 몇 개 동시에 담는가
    backend: str  # attention backend 이름


def parse_server_log(text: str) -> ServerMemory:
    """vLLM v0.34.0 서버 로그 발췌에서 메모리와 KV 줄을 읽는다.

    Args:
        text: logs/l06-*.server-excerpt.log 내용.

    Returns:
        ServerMemory. 줄이 없으면 ValueError를 낸다.

    예) parse_server_log(bf16 로그).blocks -> 856
    실제: 줄의 출처는 vllm/v1/worker/gpu_worker.py(Available KV, Actual usage),
    vllm/v1/worker/extensible_kv_cache.py(Memory after warmup, Extended), kv_cache_utils.py(size).
    """
    values: dict[str, float | int | str] = {}
    for name, pattern in _LOG_FIELDS.items():
        m = re.search(pattern, text)
        if m is None:
            raise ValueError(f"로그에 {name} 줄이 없다: {pattern}")
        raw = m.group(1).replace(",", "")  # 54,784 같은 천 단위 쉼표를 뗀다
        values[name] = int(raw) if name in ("blocks", "kv_tokens") else float(raw)
    backend = re.search(r"Using (\w+) attention backend", text)
    values["backend"] = backend.group(1) if backend else "?"
    return ServerMemory(**values)


def kv_gib_from_blocks(blocks: int, dtype_bytes: int) -> float:
    """block 수를 Qwen3-0.6B의 KV GiB로 바꾼다. 로그의 "(5.85 GiB)"를 손으로 다시 계산하는 데 쓴다.

    예) kv_gib_from_blocks(856, 2) -> 5.85, kv_gib_from_blocks(1504, 1) -> 5.14
    """
    per_token = kv_bytes_per_token(
        QWEN3_06B_LAYERS, QWEN3_06B_KV_HEADS, QWEN3_06B_HEAD_DIM, dtype_bytes
    )
    return blocks * GPU_BLOCK_TOKENS * per_token / GIB


def qwen3_06b_params() -> dict[str, int]:
    """Qwen3-0.6B의 parameter 수를 Linear, embedding, norm으로 나눠 센다.

    Linear(layer마다): q (H, heads×hd), k·v (H, kv×hd) 두 개, o (heads×hd, H), MLP 세 개 (H, I).
    norm(layer마다): 입력·attention 뒤 RMSNorm H개씩, q_norm·k_norm hd개씩. 마지막 norm H개.
    예) sum(qwen3_06b_params().values()) -> 596,049,920
    """
    h, hd = QWEN3_06B_HIDDEN, QWEN3_06B_HEAD_DIM
    attn = h * QWEN3_06B_HEADS * hd * 2 + h * QWEN3_06B_KV_HEADS * hd * 2  # q, o + k, v
    mlp = 3 * h * QWEN3_06B_INTERMEDIATE  # gate, up, down
    norm = 2 * h + 2 * hd
    return {
        "linear": QWEN3_06B_LAYERS * (attn + mlp),
        "embedding": QWEN3_06B_VOCAB * h,  # lm_head와 함께 쓴다
        "norm": QWEN3_06B_LAYERS * norm + h,
    }


def qwen3_06b_weight_gib(linear_dtype_bytes: int) -> float:
    """Linear만 linear_dtype_bytes로 두고 embedding과 norm은 bf16으로 둘 때의 weight GiB.

    실제: --quantization fp8도 embedding과 norm은 bf16으로 남긴다. per-tensor scale(4 byte씩)은 뺐다.
    예) qwen3_06b_weight_gib(2) -> 1.11, qwen3_06b_weight_gib(1) -> 0.70
    """
    p = qwen3_06b_params()
    return (p["linear"] * linear_dtype_bytes + (p["embedding"] + p["norm"]) * 2) / GIB
