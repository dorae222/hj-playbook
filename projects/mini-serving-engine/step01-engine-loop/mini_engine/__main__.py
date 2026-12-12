"""`uv run python -m mini_engine`으로 요청 하나의 step을 표로 찍는다.

예:
    uv run python -m mini_engine --prompt-len 5000 --budget 2048 --max-tokens 3
"""

from __future__ import annotations

import argparse

from mini_engine.scenarios import first_token_step, trace_single_request


def main(argv: list[str] | None = None) -> None:
    """인자를 읽어 step 표를 찍는다."""
    parser = argparse.ArgumentParser(description="요청 하나가 step 루프를 지나는 모습")
    parser.add_argument("--prompt-len", type=int, default=5, help="prompt token 수(기본 5)")
    parser.add_argument("--max-tokens", type=int, default=3, help="출력 token 수(기본 3)")
    parser.add_argument(
        "--budget", type=int, default=2048, help="한 step의 token budget(기본 2048)"
    )
    args = parser.parse_args(argv)

    records = trace_single_request(args.prompt_len, args.max_tokens, args.budget)
    print(f"prompt {args.prompt_len} token, max_tokens {args.max_tokens}, budget {args.budget}")
    print("step | num_scheduled_tokens | 위치 | 넘긴 prompt id | hidden | logits | 나온 token")
    for r in records:
        first, last = r.positions["req-0"]
        print(
            f"{r.step:4d} | {r.num_scheduled_tokens} | {first}~{last} | "
            f"{r.prompt_ids_sent['req-0']} | {list(r.hidden_shape)} | {list(r.logits_shape)} | "
            f"{r.new_token_ids['req-0']}"
        )
    print(f"step 수 {len(records)}, 첫 token이 나온 step {first_token_step(records)}")


if __name__ == "__main__":
    main()
