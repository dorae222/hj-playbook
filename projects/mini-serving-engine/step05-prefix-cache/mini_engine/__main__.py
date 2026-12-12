"""`uv run python -m mini_engine`으로 글의 block hash 예제를 찍는다. `--pool`이면 앞 단계의 block pool 예제다.

예:
    uv run python -m mini_engine                   # 기본: 요청마다 block hash, A와 C 뒤에 B가 찾는 것
    uv run python -m mini_engine --no-c            # C가 없으면 B는 hash 둘을 찾아 token 8개를 찾는다
    uv run python -m mini_engine --salt team-b     # B에 cache_salt를 붙이면 첫 hash부터 달라 하나도 못 찾는다
    uv run python -m mini_engine --pool            # 앞 단계의 표: block 8개에 A, C, B
    uv run python -m mini_engine --pool --blocks 10

짝이 되는 실제 코드: 없음. 실제 vLLM은 `vllm serve`로 띄운다. 여기서는 예제만 찍는 입구다.
"""

from __future__ import annotations

import argparse

from mini_engine.kv_cache_utils import NONE_HASH, short_hash
from mini_engine.prefix_scenarios import hash_table, probe_b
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


def print_hash_example(after_c: bool, cache_salt: str | None) -> None:
    """요청마다 block hash와, B가 hash를 하나씩 찾아보는 과정을 찍는다."""
    print(f"NONE_HASH {short_hash(NONE_HASH)}, block 하나에 token {POOL_BLOCK_SIZE}개")
    for name, hashes in hash_table().items():
        print(f"{name}: {' '.join(hashes)}")
    order = "A, C" if after_c else "A"
    result = probe_b(after_c, cache_salt)
    print(f"{order}가 끝난 뒤 B(cache_salt={cache_salt}):")
    print(
        f"B token {result.num_tokens}개, 찾는 길이의 상한 {result.max_length}, "
        f"찾아볼 hash {result.num_probes}개"
    )
    for line in result.lines():
        print(line)
    print(f"hit token {result.hit_tokens}, 새로 계산할 token {result.new_tokens}")


def print_pool_example(num_blocks: int, c_len: int, order: list[str], head_first: bool) -> None:
    """앞 단계의 block pool 예제를 돌리고 도착과 끝마다 빈 block 줄을 찍는다."""
    lens = {k: len(v) for k, v in pool_example_prompts(c_len).items()}
    print(
        f"block {num_blocks}개(0번은 null block), block 하나에 token {POOL_BLOCK_SIZE}개, prompt 길이 {lens}"
    )
    print("때 | 꺼낸 block | 내보낸 block | hit token | 빈 block 줄(앞부터)")
    for e in run_pool_example(tuple(order), num_blocks, c_len, not head_first):
        print(f"{e.when} | {_ids(e.taken)} | {_ids(e.evicted)} | {e.hit_tokens} | {_ids(e.queue)}")


def main(argv: list[str] | None = None) -> None:
    """인자를 읽어 block hash 예제나 block pool 예제를 찍는다."""
    parser = argparse.ArgumentParser(description="prefix cache hit은 어떻게 판정될까")
    parser.add_argument("--no-c", action="store_true", help="A만 끝난 뒤 B가 찾는 것을 본다")
    parser.add_argument("--salt", default=None, help="B에 붙일 cache_salt")
    parser.add_argument("--pool", action="store_true", help="앞 단계의 block pool 예제를 찍는다")
    parser.add_argument(
        "--blocks", type=int, default=POOL_NUM_BLOCKS, help="--pool: block 수(기본 8)"
    )
    parser.add_argument("--c-len", type=int, default=POOL_C_LEN, help="--pool: C의 길이(기본 22)")
    parser.add_argument("--order", nargs="+", default=list(POOL_ORDER), help="--pool: 넣는 순서")
    parser.add_argument("--head-first", action="store_true", help="--pool: 앞 block부터 돌려준다")
    args = parser.parse_args(argv)
    if args.pool:
        print_pool_example(args.blocks, args.c_len, args.order, args.head_first)
    else:
        print_hash_example(not args.no_c, args.salt)


if __name__ == "__main__":
    main()
