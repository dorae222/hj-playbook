"""글의 요청 A~D를 block으로 나눠 주고 돌려받는 과정을 step마다 출력한다.

    uv run python run.py                          # 글의 예: block 12개, block 하나에 token 4개
    uv run python run.py --block-size 2 --num-blocks 24
    uv run python run.py --layers 24 --kv-heads 2 --head-dim 64 --kv-gib 0.62 --unit 128
    uv run python run.py --layers 28 --kv-heads 8 --head-dim 128 --gpu-blocks 856 --unit 64

앞의 두 줄은 block 관리다. 셋째 줄은 글의 CPU판 예(Qwen2.5-0.5B, warmup 뒤 0.62 GiB)이고,
넷째 줄은 GPU 기록(Qwen3-0.6B, vLLM 0.34.0, 로그의 856 block)을 token 수와 GiB로 바꾼다.
"""

from __future__ import annotations

import argparse

from paged_kv import (
    GIB,
    REQUESTS,
    blocks_to_tokens_gib,
    fill_ratio,
    kv_bytes_per_token,
    kv_cache_tokens,
    replay,
)


def show_blocks(num_blocks: int, block_size: int) -> None:
    """step마다 block table과 free queue, 마지막에 연속 방식과의 비교를 출력한다."""
    _, log = replay(num_blocks, block_size)
    for rec in log:
        print(f"step {rec.step}")
        for rid, table in rec.tables.items():
            got = f"  <- 새 block {rec.new_blocks[rid]}" if rid in rec.new_blocks else ""
            print(f"  {rid}: token {rec.tokens[rid]:>2}개  block table {table}{got}")
        if rec.finished:
            print(f"  끝난 요청: {' '.join(rec.finished)}")
        print(f"  free queue: {rec.free_queue}")
    # 연속 방식은 요청마다 가장 긴 요청의 길이(prompt + 생성)를 잡아 둔다.
    max_len = max(p + g for _, p, g in REQUESTS.values())
    rows = fill_ratio(log, block_size, max_len)
    stored = sum(r.stored for r in rows)
    reserved = sum(r.reserved for r in rows)
    held = sum(r.held for r in rows)
    print(f"찬 비율: 연속({max_len} token씩) {stored / reserved:.1%}, block {stored / held:.1%}")


def show_capacity(args: argparse.Namespace) -> None:
    """KV cache 크기를 출력한다. --gpu-blocks가 있으면 block 수에서, 없으면 GiB에서 센다."""
    per_token = kv_bytes_per_token(args.layers, args.kv_heads, args.head_dim)
    if args.gpu_blocks:
        # GPU판 0.34.0은 warmup 뒤 남은 메모리를 재서 block 수를 정하고 로그에 찍는다.
        tokens, gib = blocks_to_tokens_gib(args.gpu_blocks, args.unit, per_token)
        print(f"KV {per_token:,} B/token, block {args.gpu_blocks}개 × {args.unit} token")
        print(f"  -> {tokens:,} token ({gib:.2f} GiB)")
        return
    # CPU판은 남은 GiB를 로그에 찍고, token 수는 그것을 unit 배수로 내린 값이다.
    tokens = kv_cache_tokens(args.kv_gib * GIB, per_token, args.unit)
    print(f"KV {per_token:,} B/token, {args.kv_gib} GiB -> {tokens:,} token")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """손잡이를 읽는다. argv가 None이면 명령줄을 읽는다(테스트는 빈 목록을 넘긴다)."""
    p = argparse.ArgumentParser(description="PagedAttention block 관리와 KV cache 크기")
    p.add_argument("--num-blocks", type=int, default=12, help="null block 포함 block 수")
    p.add_argument("--block-size", type=int, default=4, help="block 하나의 token 수")
    p.add_argument("--layers", type=int, help="KV cache 크기 계산: layer 수(주면 계산한다)")
    # 기본값은 글의 CPU판 예 Qwen2.5-0.5B(KV head 2, head_dim 64)다.
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--head-dim", type=int, default=64)
    p.add_argument("--kv-gib", type=float, default=0.62, help="warmup 뒤 KV cache에 남은 GiB")
    p.add_argument("--gpu-blocks", type=int, help="GPU 로그의 'Extended KV cache to N blocks'")
    p.add_argument("--unit", type=int, default=128, help="block 하나의 token 수(CPU 128, GPU 64)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """손잡이를 읽어 block 재현을 출력하고, --layers가 있으면 KV cache 크기도 센다."""
    args = parse_args(argv)
    show_blocks(args.num_blocks, args.block_size)
    if args.layers:
        show_capacity(args)


if __name__ == "__main__":
    main()
