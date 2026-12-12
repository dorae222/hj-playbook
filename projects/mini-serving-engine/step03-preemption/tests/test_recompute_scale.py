"""실제 모델 규모에서 선점 한 번이 버리는 KV cache와 재계산 step 수를 글의 값과 맞춰 본다.

글: "KV cache가 모자라면 scheduler는 누구를 내보낼까? (선점과 재계산)"
요청: Qwen3-0.6B, prompt 16,384 token에 출력 1,000 token을 쓴 요청 하나를 선점한다.
돌려준 block을 다른 요청이 모두 가져갔다고 보고(prefix caching 없음), token 전체를 다시 계산한다.
"""

import pytest

from mini_engine.config import EngineConfig, ModelConfig
from mini_engine.engine_core import EngineCore
from mini_engine.request import Request
from mini_engine.scenarios import discarded_kv_bytes, make_prompt_ids, recompute_chunks


def test_kv_bytes_per_token():
    # 글: token 하나의 KV cache = 2(K,V) × 28 × 8 × 128 × 2 byte = 114,688 byte = 112 KiB.
    assert ModelConfig().kv_bytes_per_token == 114_688


def test_discarded_bytes_one_request():
    # 글: 이 요청은 선점 한 번에 17,383 token(마지막 출력은 아직 계산 전)의 KV cache를 버린다.
    assert discarded_kv_bytes(16_384 + 1_000 - 1) == 1_993_621_504
    # 1,993,621,504 byte = 1.86 GiB.
    assert round(discarded_kv_bytes(17_383) / 2**30, 2) == 1.86


@pytest.mark.parametrize(
    ("budget", "num_decoding", "num_steps", "per_step", "last"),
    [
        # 글: budget 2048, decode 0개 → step당 2,048, 9 step, 마지막 1,000.
        (2048, 0, 9, 2048, 1000),
        # 글: budget 2048, decode 100개 → step당 1,948, 9 step, 마지막 1,800.
        (2048, 100, 9, 1948, 1800),
        # 글: budget 8192, decode 100개 → step당 8,092, 3 step, 마지막 1,200.
        (8192, 100, 3, 8092, 1200),
    ],
)
def test_recompute_steps(budget, num_decoding, num_steps, per_step, last):
    chunks = recompute_chunks(budget, num_decoding)
    # 글의 "다시 계산" 줄: step 수와 마지막 조각.
    assert len(chunks) == num_steps
    assert chunks[-1] == last
    # 마지막 앞은 모두 budget에서 decode 몫을 뺀 수다.
    assert set(chunks[:-1]) == {per_step}
    # 다시 계산한 token은 prompt와 출력을 합친 17,384개다.
    assert sum(chunks) == 17_384


def test_first_answer_took_one_step_per_token():
    core = EngineCore(EngineConfig(max_num_batched_tokens=2048, run_model=False))
    core.add_request(Request("long", make_prompt_ids(16_384), 1_000))
    recs = core.run_until_done()
    # 글: 처음 답을 쓸 때 출력 1,000개에 든 step은 1,000(한 step에 출력 token 하나). 재계산은 9 step이다.
    assert sum(1 for r in recs if r.new_token_ids.get("long")) == 1_000
