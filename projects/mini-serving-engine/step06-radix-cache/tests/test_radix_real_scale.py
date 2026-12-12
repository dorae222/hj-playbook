"""실제 규모(Qwen3-0.6B)에서 page 크기마다의 hit을 글의 표와 맞춘다.

글: "SGLang의 radix tree는 prefix를 어떻게 찾고 지울까? (radix_cache.py 읽기)"
"""

import pytest

from mini_engine.config import ModelConfig
from mini_engine.radix_scenarios import (
    prefix_sweep,
    real_scale_table,
    resend_table,
    vllm_vs_sglang,
)


def test_kv_bytes_per_token():
    # 글: Qwen3-0.6B라면 token 하나의 KV가 112 KiB다(114,688 B).
    assert ModelConfig().kv_bytes_per_token == 114_688 == 112 * 1024


@pytest.mark.parametrize(
    ("prefix", "page", "hit", "mib"),
    [
        # 출력: prefix 80 → page 1/4/16 hit 80, page 64 hit 64(다시 계산 16 token, 1.8 MiB).
        (80, 1, 80, 0.0),
        (80, 4, 80, 0.0),
        (80, 16, 80, 0.0),
        (80, 64, 64, 1.8),
        # 글의 표: 341 token → page 1 hit 341, page 16 hit 336(5), page 64 hit 320(21 token, 2.3 MiB).
        (341, 1, 341, 0.0),
        (341, 4, 340, 0.1),
        (341, 16, 336, 0.5),
        (341, 64, 320, 2.3),
    ],
)
def test_real_scale_table(prefix, page, hit, mib):
    rows = {(r.prefix, r.page_size): r for r in real_scale_table()}
    r = rows[(prefix, page)]
    # 출력: 상한 = prefix + 질문 20 - 1(99, 360).
    assert r.bound == prefix + 19
    assert (r.hit, round(r.recompute_mib, 1)) == (hit, mib)


def test_resend_same_prompt():
    # 글: 같은 1,024 token prompt를 다시 보내면 page 1에서 1,023, page 64에서 960 token이 hit한다.
    # 출력: page 16은 1008. 1025 token이면 상한 1024가 모든 page 크기의 배수라 모두 1024.
    assert resend_table() == [
        (1024, 1, 1023),
        (1024, 16, 1008),
        (1024, 64, 960),
        (1025, 1, 1024),
        (1025, 16, 1024),
        (1025, 64, 1024),
    ]


def test_prefix_sweep():
    # 출력 "값 바꾸기": page 1은 prefix 전체, page 64는 64의 배수로 내려 맞춘다.
    assert prefix_sweep() == [
        (60, 60, 0),
        (64, 64, 64),
        (65, 65, 64),
        (100, 100, 64),
        (127, 127, 64),
        (128, 128, 128),
        (200, 200, 192),
        (341, 341, 320),
        (500, 500, 448),
    ]


def test_page_1_reuses_what_vllm_block_64_leaves():
    # 글: page 크기가 1이면 vLLM의 block 64에서 남던 21 token까지 모두 다시 쓴다(320 → 341).
    assert vllm_vs_sglang() == {
        "vLLM block hash, block 64": 320,
        "SGLang radix tree, page 1": 341,
    }
