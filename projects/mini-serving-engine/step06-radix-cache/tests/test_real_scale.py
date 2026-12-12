"""실제 기본값에서 16,384 token prompt의 prefill이 몇 step에 나뉘는지 글의 표와 맞춰 본다.

글: "vLLM scheduler는 한 step에 token을 어떻게 나눌까? (scheduler.py의 schedule 읽기)"
decode 중인 요청 k개가 step마다 1 token씩 먼저 받고, 남은 budget을 긴 prompt가 받는다.
"""

import pytest

from mini_engine.config import default_max_num_seqs, default_token_budget
from mini_engine.scenarios import long_prompt_chunks


@pytest.mark.parametrize(
    ("budget", "num_decoding", "num_steps", "last"),
    [
        # 글의 출력 블록: budget 2048, decode 0개 → 2048씩 8 step.
        (2048, 0, 8, 2048),
        # budget 2048, decode 100개 → step당 1,948, 9 step, 마지막 800.
        (2048, 100, 9, 800),
        # 재료 계산의 나머지 줄: decode 255개 → step당 1,793, 10 step, 마지막 247.
        (2048, 255, 10, 247),
        # budget 8192(H100급) → 2 step.
        (8192, 0, 2, 8192),
        (8192, 100, 3, 200),
        (8192, 255, 3, 510),
    ],
)
def test_long_prompt_steps(budget, num_decoding, num_steps, last):
    chunks = long_prompt_chunks(budget, num_decoding)
    # 글의 "step 수" 열.
    assert len(chunks) == num_steps
    # 글의 "마지막" 열.
    assert chunks[-1] == last
    # 마지막 조각 앞은 모두 budget에서 decode 몫을 뺀 수다.
    assert set(chunks[:-1]) <= {budget - num_decoding}
    # 조각을 다 더하면 prompt 전체다.
    assert sum(chunks) == 16384


@pytest.mark.parametrize(
    ("gib", "name", "seqs"),
    [
        # 글의 기본값 표: 그 밖(A100, RTX 3090 등) → max_num_seqs 256.
        (80, "NVIDIA A100-SXM4-80GB", 256),
        (24, "NVIDIA GeForce RTX 3090", 256),
        # 70GiB 이상, A100 제외(H100 등) → 1024.
        (80, "NVIDIA H100 80GB HBM3", 1024),
        # 160GiB 이상(B200 등) → 1024.
        (180, "NVIDIA B200", 1024),
    ],
)
def test_default_max_num_seqs(gib, name, seqs):
    assert default_max_num_seqs(gib, name) == seqs
    # 같은 표의 budget 열: 2048, 8192, 16384 가운데 하나.
    assert default_token_budget(gib, name) in (2048, 8192, 16384)
