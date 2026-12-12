"""step04 과제의 답을 코드로 확인한다. 이 단계 폴더에서 `uv run python -m solutions.check`."""

from __future__ import annotations

import math

from mini_engine.scenarios import (
    POOL_BLOCK_SIZE,
    b_hit_tokens,
    pool_event,
    run_pool_example,
)

# 과제 1에서 훑을 block 수(null block 포함). 7개(B hit 0)부터 10개(아무것도 내보내지 않음)까지.
BLOCK_COUNTS = (7, 8, 9, 10)
# 과제 2에서 훑을 가장 짧은 C. A의 질문(2 token)보다 길고 block 3개를 쓰는 길이부터.
MIN_C_LEN = 9
# system prompt가 차지하는 block 수(8 token / 4).
SYSTEM_BLOCKS = 2


def expected_hit(num_blocks: int, c_len: int) -> int:
    """과제 2의 식. C가 쓰는 block 수 k로 B의 hit token 수를 정한다."""
    k = math.ceil(c_len / POOL_BLOCK_SIZE)
    # 3번과 빈 block을 합친 수. C가 이보다 많이 꺼내면 2번, 1번 차례로 닿는다.
    spare = num_blocks - 3
    reached = min(max(k - spare, 0), SYSTEM_BLOCKS)
    return (SYSTEM_BLOCKS - reached) * POOL_BLOCK_SIZE


def check_block_counts() -> None:
    """과제 1: block 수마다 B의 hit과 B가 받을 때 내보낸 block."""
    expected = {7: (0, [2, 6, 5]), 8: (4, [7, 6]), 9: (8, [7]), 10: (8, [])}
    for n in BLOCK_COUNTS:
        b = pool_event(run_pool_example(num_gpu_blocks=n), "B 도착")
        print(f"과제 1: block {n:2d} → B hit {b.hit_tokens}, B가 내보낸 block {b.evicted}")
        assert (b.hit_tokens, b.evicted) == expected[n]


def check_c_length_formula() -> None:
    """과제 2: 식이 block 7~10개, C가 들어갈 수 있는 모든 길이에서 맞는지."""
    for n in BLOCK_COUNTS:
        # C가 들어갈 수 있는 가장 긴 길이는 요청에게 줄 수 있는 block 전부(N - 1개)다.
        lens = range(MIN_C_LEN, POOL_BLOCK_SIZE * (n - 1) + 1)
        hits = {c: b_hit_tokens(n, c) for c in lens}
        assert all(hits[c] == expected_hit(n, c) for c in lens)
        edges = [c for c in lens if c > MIN_C_LEN and hits[c] != hits[c - 1]]
        print(f"과제 2: block {n:2d} → hit이 바뀌는 C 길이 {edges}")


def check_abca() -> None:
    """과제 3: A, B, C, A 순서에서 B, C, 마지막 A."""
    events = run_pool_example(("A", "B", "C", "A"))
    b = pool_event(events, "B 도착")
    c = pool_event(events, "C 도착")
    last_a = [e for e in events if e.when == "A 도착"][-1]
    print(f"과제 3: B hit {b.hit_tokens} {b.block_table}, C가 내보낸 block {c.evicted}")
    print(f"과제 3: 마지막 A hit {last_a.hit_tokens}, 받은 block {last_a.block_table}")
    assert (b.hit_tokens, b.block_table) == (8, [1, 2, 3, 4])
    assert c.evicted == [3, 2]
    # 10 token 가운데 4개를 찾고 6개를 계산한다.
    assert (last_a.hit_tokens, 10 - last_a.hit_tokens) == (4, 6)


def main() -> None:
    """과제 1~3의 답을 찍고 assert로 확인한다."""
    check_block_counts()
    check_c_length_formula()
    check_abca()
    print("모두 맞다")


if __name__ == "__main__":
    main()
