"""모델 크기에서 나오는 값, 기본 token budget, 프로세스 수를 글의 숫자와 맞춰 본다.

글: "vLLM에서 요청 하나는 어느 함수들을 지날까? (API server에서 model runner까지)"
"""

import pytest

from mini_engine.config import ModelConfig, default_token_budget
from mini_engine.processes import count_processes


def test_qwen3_shapes():
    cfg = ModelConfig()
    # 글: Qwen3-0.6B의 hidden_size 1024, layer 28개, vocab 151,936(config.json).
    assert (cfg.hidden_size, cfg.num_layers, cfg.vocab_size) == (1024, 28, 151936)


def test_kv_bytes_per_token():
    # Qwen3-0.6B의 token 하나 KV: 2 × 28 × 8 × 128 × 2 byte = 114,688 byte = 112 KiB.
    # 뒤 단계(선점, block pool)의 실제 규모 계산이 이 값을 쓴다.
    assert ModelConfig().kv_bytes_per_token == 114_688
    assert ModelConfig().kv_bytes_per_token / 1024 == 112


@pytest.mark.parametrize(
    ("mem_gib", "name", "budget"),
    [
        # 글: 메모리가 70GiB보다 적은 GPU는 2,048.
        (24, "NVIDIA GeForce RTX 4090", 2048),
        # 글: A100은 80GB여도 2,048(사실 검수에서 바로잡은 문장).
        (80, "NVIDIA A100-SXM4-80GB", 2048),
        # 글: H100은 8,192.
        (80, "NVIDIA H100 80GB HBM3", 8192),
        # 글: 160GiB 이상은 16,384.
        (180, "NVIDIA B200", 16384),
    ],
)
def test_default_token_budget(mem_gib, name, budget):
    assert default_token_budget(mem_gib, name) == budget


@pytest.mark.parametrize(
    ("kwargs", "total"),
    [
        # 글: GPU 한 장이면 API server 1 + engine core 1 = 2(worker는 engine core 안에 있다).
        ({}, 2),
        # 글: -tp=4이면 API server 1 + engine core 1 + GPU worker 4 = 6.
        ({"tp": 4}, 6),
        # 글: -tp=2 -dp=4이면 API server 4 + engine core 4 + GPU worker 8 + DP coordinator 1 = 17.
        ({"tp": 2, "dp": 4}, 17),
    ],
)
def test_process_count(kwargs, total):
    assert count_processes(**kwargs)["total"] == total
