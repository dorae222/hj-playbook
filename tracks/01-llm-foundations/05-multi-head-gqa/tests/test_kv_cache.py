"""KV cache 크기 계산이 글 「KV cache는 메모리를 얼마나 쓸까?」의 숫자와 같은지 지킨다."""

import pytest
from kv_cache import (
    GB,
    GIB,
    GPT2,
    GPU_MEMORY_GB,
    OPT_13B,
    QWEN3_06B,
    QWEN25_7B,
    QWEN25_7B_MHA,
    QWEN25_7B_PARAMS,
    KVShape,
    requests_that_fit,
    tokens_that_fit,
)

FREE = GPU_MEMORY_GB * GB - QWEN25_7B_PARAMS * 2  # 80GB에서 BF16 weight를 뺀 나머지


def test_toy_and_gpt2():
    toy = KVShape(layers=1, kv_heads=1, head_dim=4)
    # 글: 장난감(layer 1, head 1, 4차원) token 하나 값 8개 16 byte, 네 개 64 byte
    assert (toy.values_per_token(), toy.bytes_per_token(), toy.cache_bytes(4)) == (8, 16, 64)
    # 글: GPT-2 token 하나 값 18,432개, FP32 73,728 byte, 1,024 token 75,497,472 byte
    assert (GPT2.values_per_token(), GPT2.bytes_per_token()) == (18_432, 73_728)
    assert GPT2.cache_bytes(1024) == 75_497_472


def test_qwen25_7b_gqa_saves_seven_times():
    # 글: Qwen2.5-7B token 하나 57,344 byte, KV head를 28개로 두면 401,408 byte(7배)
    assert QWEN25_7B.bytes_per_token() == 57_344
    assert QWEN25_7B_MHA.bytes_per_token() == 401_408 == 7 * QWEN25_7B.bytes_per_token()
    # 글: 32,768 token이면 1.879GB와 13.153GB
    assert round(QWEN25_7B.cache_bytes(32_768) / GB, 3) == 1.879
    assert round(QWEN25_7B_MHA.cache_bytes(32_768) / GB, 3) == 13.153


@pytest.mark.parametrize(
    "length, gqa, mha", [(1024, 1103, 157), (4096, 275, 39), (8192, 137, 19), (32768, 34, 4)]
)
def test_requests_that_fit(length, gqa, mha):
    # 글: weight를 뺀 64.77GB에 담는 요청 수
    assert round(FREE / GB, 2) == 64.77
    assert (
        requests_that_fit(FREE, QWEN25_7B, length),
        requests_that_fit(FREE, QWEN25_7B_MHA, length),
    ) == (gqa, mha)


def test_tokens_that_fit_and_opt():
    # 글: 담을 수 있는 token 1,129,477개와 161,353개
    assert (tokens_that_fit(FREE, QWEN25_7B), tokens_that_fit(FREE, QWEN25_7B_MHA)) == (
        1_129_477,
        161_353,
    )
    # 글(PagedAttention 논문의 예): OPT-13B token 하나 800 KiB, 2,048 token 1,677,721,600 byte = 1.562 GiB
    assert OPT_13B.bytes_per_token() == 819_200 == 800 * 1024
    assert OPT_13B.cache_bytes(2048) == 1_677_721_600
    assert f"{OPT_13B.cache_bytes(2048) / GIB:.3f}" == "1.562"


def test_qwen3_06b():
    # Qwen3-0.6B: 2 × 28 × 8 × 128 × 2 byte = 114,688 byte(112 KiB)
    assert QWEN3_06B.bytes_per_token() == 114_688
