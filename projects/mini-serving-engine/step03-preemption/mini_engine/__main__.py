"""`uv run python -m mini_engine`으로 글의 선점 예제(block 10개에 요청 넷)를 step마다 표로 찍는다.

예:
    uv run python -m mini_engine               # 기본: block 10개, 6 step. step 5에 C가 D를 선점한다
    uv run python -m mini_engine --blocks 12   # block 12개: 선점이 없다
    uv run python -m mini_engine --blocks 11   # block 11개: D가 스스로 나간다
    uv run python -m mini_engine --blocks 8 --steps 8
"""

from __future__ import annotations

import argparse

from mini_engine.scenarios import (
    EXAMPLE_NUM_BLOCKS,
    block_map,
    kv_tokens_after,
    make_preempt_example_core,
    output_steps,
    run_steps,
    split_text,
)

# 표에 찍을 step 수의 기본값. 글의 예제 표가 step 6까지 보인다.
DEFAULT_STEPS = 6


def main(argv: list[str] | None = None) -> None:
    """인자를 읽어 선점 예제를 돌리고 step 표를 찍는다."""
    parser = argparse.ArgumentParser(description="KV cache block이 모자라면 누구를 내보낼까")
    parser.add_argument("--blocks", type=int, default=EXAMPLE_NUM_BLOCKS, help="block 수(기본 10)")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="돌릴 step 수(기본 6)")
    args = parser.parse_args(argv)

    core = make_preempt_example_core(args.blocks)
    print(f"block {args.blocks}개(한 block에 token 4개), budget 8, A는 출력 6개에서 끝남")
    print("step | 나눔 | 선점(원한 요청→나간 요청) | block 지도 | 빈 block | KV token | waiting")
    for _ in range(args.steps):
        # step을 하나씩 돌려야 그 step 직후의 waiting 목록을 찍을 수 있다.
        records = run_steps(core, 1)
        if not records:
            break
        (r,) = records
        pre = ", ".join(f"{a}→{b}" for a, b in r.preemptions) or "-"
        waiting = ",".join(q.request_id for q in core.scheduler.waiting) or "-"
        print(
            f"{r.step:4d} | {split_text(r)} | {pre} | {block_map(r, args.blocks)} | "
            f"{r.num_free_blocks} | {kv_tokens_after(r)} | {waiting}"
        )
    print(f"D의 출력 token이 나온 step: {output_steps(core.history, 'D')}")
    print(f"선점 통계: {core.scheduler.stats}")


if __name__ == "__main__":
    main()
