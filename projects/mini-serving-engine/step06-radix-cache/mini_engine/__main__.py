"""`uv run python -m mini_engine`으로 글의 radix tree 예제를 찍는다. `--hash`면 앞 단계의 block hash 예제다.

예:
    uv run python -m mini_engine                  # 기본: 요청 A, B, C, E를 차례로(KV cache 자리 30 token, page 1)
    uv run python -m mini_engine --order ACB      # 순서만 바꾸면 B의 hit이 0이 된다
    uv run python -m mini_engine --lock           # 실행 중인 B가 잠근 node는 지우지 못한다
    uv run python -m mini_engine --bound          # tree에 B가 통째로 있어도 같은 B는 13 token만 hit한다
    uv run python -m mini_engine --real           # Qwen3-0.6B 크기에서 page 크기마다의 hit
    uv run python -m mini_engine --hash           # 앞 단계: 요청마다 block hash, A와 C 뒤에 B가 찾는 것

짝이 되는 실제 코드: 없음. 실제 SGLang은 `python -m sglang.launch_server`로 띄운다. 여기서는 예제만 찍는 입구다.
"""

from __future__ import annotations

import argparse

from mini_engine.kv_cache_utils import NONE_HASH, short_hash
from mini_engine.prefix_scenarios import hash_table, probe_b
from mini_engine.radix_scenarios import (
    RADIX_NUM_SLOTS,
    RADIX_PAGE_SIZE,
    bound_demo,
    lock_demo,
    order_traces,
    probe_d,
    real_scale_table,
    resend_table,
)
from mini_engine.scenarios import POOL_BLOCK_SIZE


def print_order(order: str) -> None:
    """요청을 order 차례로 보내며 찾기, 나누기, 지우기, tree를 찍는다. B 다음에는 D를 찾기만 한다."""
    print(
        f"== 순서 {', '.join(order)} (KV cache 자리 {RADIX_NUM_SLOTS} token, page 크기 {RADIX_PAGE_SIZE}) =="
    )
    for trace in order_traces(order):
        print("\n".join(trace.lines()))
        if trace.name == "B" and order.startswith("AB"):
            d = probe_d()
            print(
                f"D 찾기만: 첫 token {d.first_token}, root의 자식 첫 token {d.root_children} -> hit {d.hit}"
            )


def print_lock() -> None:
    """실행 중인 요청의 잠금 예제를 찍는다."""
    r = lock_demo()
    print(f"B 실행 중: hit {r.hit} token, 잠근 node [{r.locked}] lock_ref {r.lock_ref}")
    print(f"지울 수 있는 leaf: {', '.join(f'[{s}]' for s in r.evictable)}")
    got = sum(len(e.key) for e in r.evicted)
    print(f"{r.requested} token을 지우려 했지만 지운 token {got}개, 남은 tree:")
    print("\n".join("    " + line for line in r.tree_lines))


def print_real() -> None:
    """실제 규모의 page 크기별 hit을 찍는다."""
    print("== 공통 prefix 뒤에 질문 20 token (Qwen3-0.6B, token 하나의 KV 112 KiB) ==")
    for r in real_scale_table():
        print(
            f"prefix {r.prefix:3d}, page {r.page_size:2d}: 상한 {r.bound}, hit {r.hit:3d}, "
            f"다시 계산 {r.recompute:2d} token ({r.recompute_mib:.1f} MiB)"
        )
    print("== 같은 prompt를 다시 보낸 요청 ==")
    for n, page, hit in resend_table():
        print(f"prompt {n} token, page {page:2d}: 상한 {n - 1}, hit {hit}")


def print_hash_example() -> None:
    """앞 단계의 block hash 예제: A와 C 뒤에 B가 hash를 하나씩 찾는다."""
    print(f"NONE_HASH {short_hash(NONE_HASH)}, block 하나에 token {POOL_BLOCK_SIZE}개")
    for name, hashes in hash_table().items():
        print(f"{name}: {' '.join(hashes)}")
    result = probe_b(after_c=True)
    print("\n".join(result.lines()))
    print(f"hit token {result.hit_tokens}, 새로 계산할 token {result.new_tokens}")


def main(argv: list[str] | None = None) -> None:
    """인자를 읽어 예제 하나를 찍는다."""
    parser = argparse.ArgumentParser(
        description="SGLang의 radix tree는 prefix를 어떻게 찾고 지울까"
    )
    parser.add_argument("--order", default="ABCE", help="요청을 보내는 차례(A, B, C, E 가운데)")
    parser.add_argument("--lock", action="store_true", help="실행 중인 요청의 잠금 예제")
    parser.add_argument("--bound", action="store_true", help="찾는 길이의 상한 예제")
    parser.add_argument("--real", action="store_true", help="실제 규모의 page 크기별 hit")
    parser.add_argument("--hash", action="store_true", help="앞 단계의 block hash 예제")
    args = parser.parse_args(argv)
    if args.lock:
        print_lock()
    elif args.bound:
        print("\n".join(bound_demo().lines()))
    elif args.real:
        print_real()
    elif args.hash:
        print_hash_example()
    else:
        print_order(args.order)


if __name__ == "__main__":
    main()
