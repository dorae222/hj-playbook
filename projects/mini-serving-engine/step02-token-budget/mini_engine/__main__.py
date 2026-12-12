"""`uv run python -m mini_engine`으로 글의 예제(budget 8에 요청 넷)를 step마다 표로 찍는다.

예:
    uv run python -m mini_engine                       # 기본: budget 8, chunked prefill 켬
    uv run python -m mini_engine --no-chunked-prefill  # C에서 멈추는 모습
    uv run python -m mini_engine --threshold 4         # D가 C보다 먼저 첫 token을 내는 모습
    uv run python -m mini_engine --budget 16 --steps 2
"""

from __future__ import annotations

import argparse

from mini_engine.scenarios import EXAMPLE_BUDGET, kv_tokens_after, make_example_core, run_steps

# 표에 찍을 step 수의 기본값. 글의 예제 표가 4 step까지 보인다.
DEFAULT_STEPS = 4


def main(argv: list[str] | None = None) -> None:
    """인자를 읽어 예제를 돌리고 step 표를 찍는다."""
    parser = argparse.ArgumentParser(description="running 먼저, waiting은 도착 순서대로")
    parser.add_argument("--budget", type=int, default=EXAMPLE_BUDGET, help="token budget(기본 8)")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="돌릴 step 수(기본 4)")
    parser.add_argument("--threshold", type=int, default=0, help="long_prefill_token_threshold")
    parser.add_argument("--no-chunked-prefill", action="store_true", help="chunked prefill 끄기")
    args = parser.parse_args(argv)

    core = make_example_core(args.budget, not args.no_chunked_prefill, args.threshold)
    chunked = not args.no_chunked_prefill
    print(f"budget {args.budget}, chunked prefill {chunked}, threshold {args.threshold}")
    print("처음: running A, B(decode 중) / waiting C(prompt 10), D(prompt 3)")
    print("step | 나눔 | 합 | 남은 budget | 첫 token | KV에 든 token | waiting")
    seen: set[str] = set()
    for _ in range(args.steps):
        # step을 하나씩 돌려야 그 step 직후의 waiting 목록을 찍을 수 있다.
        (r,) = run_steps(core, 1)
        total = sum(r.num_scheduled_tokens.values())
        # 처음으로 token을 낸 요청만 "첫 token" 칸에 적는다.
        firsts = [n for n in "CD" if r.new_token_ids.get(n) and n not in seen]
        seen.update(firsts)
        waiting = ",".join(q.request_id for q in core.scheduler.waiting) or "-"
        print(
            f"{r.step:4d} | {r.num_scheduled_tokens} | {total} | {args.budget - total} | "
            f"{','.join(firsts) or '-'} | {kv_tokens_after(r)} | {waiting}"
        )


if __name__ == "__main__":
    main()
