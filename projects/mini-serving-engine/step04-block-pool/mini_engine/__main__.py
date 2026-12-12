"""`uv run python -m mini_engine`으로 글의 block pool 예제(block 8개에 요청 A, C, B)를 표로 찍는다.

예:
    uv run python -m mini_engine                   # 기본: block 8개, C는 22 token. B는 token 4개를 찾는다
    uv run python -m mini_engine --order A B       # C가 없으면 B는 token 8개를 찾는다
    uv run python -m mini_engine --head-first      # 앞 block부터 돌려주면 B는 하나도 찾지 못한다
    uv run python -m mini_engine --blocks 10       # block이 넉넉하면 아무것도 내보내지 않는다
    uv run python -m mini_engine --c-len 26        # C가 길면 A의 block 둘을 모두 가져간다
"""

from __future__ import annotations

import argparse

from mini_engine.scenarios import (
    POOL_BLOCK_SIZE,
    POOL_C_LEN,
    POOL_NUM_BLOCKS,
    POOL_ORDER,
    pool_example_prompts,
    run_pool_example,
)


def _ids(ids: list[int]) -> str:
    """block id 목록을 "1,2,3" 꼴로. 비면 "-"."""
    return ",".join(map(str, ids)) or "-"


def main(argv: list[str] | None = None) -> None:
    """인자를 읽어 block pool 예제를 돌리고 도착과 끝마다 빈 block 줄을 찍는다."""
    parser = argparse.ArgumentParser(description="KV cache block을 어떻게 나눠 주고 돌려받을까")
    parser.add_argument(
        "--blocks", type=int, default=POOL_NUM_BLOCKS, help="null block을 넣은 block 수(기본 8)"
    )
    parser.add_argument("--c-len", type=int, default=POOL_C_LEN, help="C의 prompt 길이(기본 22)")
    parser.add_argument(
        "--order", nargs="+", default=list(POOL_ORDER), help="요청을 넣는 순서(기본 A C B)"
    )
    parser.add_argument(
        "--head-first", action="store_true", help="끝난 요청의 block을 앞 block부터 돌려준다"
    )
    args = parser.parse_args(argv)

    lens = {k: len(v) for k, v in pool_example_prompts(args.c_len).items()}
    print(
        f"block {args.blocks}개(0번은 null block), block 하나에 token {POOL_BLOCK_SIZE}개, prompt 길이 {lens}"
    )
    print("때 | 꺼낸 block | 내보낸 block | hit token | 빈 block 줄(앞부터)")
    events = run_pool_example(tuple(args.order), args.blocks, args.c_len, not args.head_first)
    for e in events:
        print(f"{e.when} | {_ids(e.taken)} | {_ids(e.evicted)} | {e.hit_tokens} | {_ids(e.queue)}")


if __name__ == "__main__":
    main()
