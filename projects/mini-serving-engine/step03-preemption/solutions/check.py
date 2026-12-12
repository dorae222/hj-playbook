"""step03 과제의 답을 코드로 확인한다. 이 단계 폴더에서 `uv run python -m solutions.check`."""

from __future__ import annotations

import math

import numpy as np

from mini_engine.model_runner import KEY, VALUE
from mini_engine.scenarios import (
    EXAMPLE_BLOCK_SIZE,
    make_preempt_example_core,
    recompute_chunks,
    run_steps,
    split_text,
)

# 과제 1에서 훑을 block 수. 8개(step 4 뒤 빈 block 0개)부터 12개(선점 없음)까지.
BLOCK_COUNTS = range(8, 13)
# 과제 2: prompt 16,384 + 출력 1,000.
RECOMPUTE_TOKENS = 16_384 + 1_000
# 과제 3에서 볼 block 수와 D가 처음 받은 block 번호.
SELF_PREEMPT_BLOCKS = 11
D_FIRST_BLOCK = 7


def preemption_row(num_blocks: int) -> tuple[list[tuple[str, str]], int, str]:
    """block 수 하나에서 step 5의 (선점 목록, 버린 KV token 수, 나눔)."""
    core = make_preempt_example_core(num_blocks)
    step5 = run_steps(core, 5)[-1]
    return step5.preemptions, core.scheduler.stats.num_discarded_tokens, split_text(step5)


def check_leftover_block() -> None:
    """과제 3: block 11개에서 D가 돌려준 block 7이 남아 있고, 그 값이 D의 위치 0~3과 같은지 본다."""
    core = make_preempt_example_core(SELF_PREEMPT_BLOCKS)
    recs = run_steps(core, 6)
    free = list(core.scheduler.kv_cache_manager.free_block_queue)
    print(f"과제 3: step 6 뒤 빈 block {free}, D의 block {recs[-1].block_table['D']}")
    assert D_FIRST_BLOCK in free
    # block 7의 칸 28~31 = D의 위치 0~3.
    start = D_FIRST_BLOCK * EXAMPLE_BLOCK_SIZE
    flat = core.model_runner.kv_cache.reshape(2, -1, 16)  # (2, 칸 수, 16)
    k, v = core.model_runner.read_kv("D")  # (5, 16) 둘
    old_k = flat[KEY, start : start + EXAMPLE_BLOCK_SIZE]
    old_v = flat[VALUE, start : start + EXAMPLE_BLOCK_SIZE]
    assert np.allclose(old_k, k[:4], atol=1e-5) and np.allclose(old_v, v[:4], atol=1e-5)
    # 이 단계의 D는 5개를 모두 다시 계산한다. block 7을 쓸 수 있다면 5 - 4 = 1개.
    assert recs[-1].num_scheduled_tokens["D"] == 5


def main() -> None:
    """과제 1~3의 답을 찍고 assert로 확인한다."""
    table = {n: preemption_row(n) for n in BLOCK_COUNTS}
    for n, (pre, discarded, split) in table.items():
        print(f"과제 1: block {n:2d} → 선점 {pre}, 버린 KV {discarded}, step 5 {split}")
    assert table[8][:2] == ([("A", "D"), ("B", "C")], 16)
    assert table[9][:2] == ([("B", "D"), ("C", "C")], 16)
    assert table[10][:2] == ([("C", "D")], 4)
    assert table[11][:2] == ([("D", "D")], 4)
    assert table[12][:2] == ([], 0)

    for budget, num_decoding in ((8192, 0), (4096, 100)):
        chunks = recompute_chunks(budget, num_decoding)
        # 식: ceil(17,384 / (budget - decode 수)).
        expected = math.ceil(RECOMPUTE_TOKENS / (budget - num_decoding))
        print(f"과제 2: budget {budget}, decode {num_decoding} → {len(chunks)} step, {chunks}")
        assert len(chunks) == expected
    assert recompute_chunks(8192, 0)[-1] == 1000
    assert recompute_chunks(4096, 100)[-1] == 1400

    check_leftover_block()
    print("모두 맞다")


if __name__ == "__main__":
    main()
