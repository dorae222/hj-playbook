"""글의 요청 A~D를 static과 continuous batching으로 돌려 step 표를 출력한다. Triton delay 표도 낸다.

uv run python run.py                                   # 글의 예: max_num_seqs=3, budget=8
uv run python run.py --max-num-seqs 4 --budget 16
uv run python run.py --delays 0 1 2 3 4 --max-batch-size 2
"""

from __future__ import annotations

import argparse

from batching import (
    PAPER_REQS,
    Result,
    dynamic_batching,
    latencies,
    linear_exec_ms,
    run_continuous,
    run_static,
)


def show(title: str, r: Result) -> None:
    """step 표와 요약 한 줄."""
    print(f"[{title}]")
    print("step  scheduled              sampled   finished  waiting")
    for s in r.steps:
        sched = " ".join(f"{k}:{v}" for k, v in s.scheduled.items())
        print(
            f"{s.step:>4}  {sched:<22} {' '.join(s.sampled) or '-':<9} "
            f"{' '.join(s.finished) or '-':<9} {' '.join(s.waiting) or '-'}"
        )
    pairs = ", ".join(f"{n} ({r.first_token[n]}, {r.finish[n]})" for n in sorted(r.finish))
    print(f"(첫 token, 끝) {pairs}")
    print(
        f"{len(r.steps)} step, 기다린 step 합 {r.wait_sum(PAPER_REQS)}, step당 요청 {r.requests_per_step():.2f}"
    )


def main(argv: list[str] | None = None) -> None:
    """손잡이를 읽어 두 방식과 delay 표를 출력한다."""
    p = argparse.ArgumentParser(description="static, continuous, dynamic batching 비교")
    p.add_argument("--max-num-seqs", type=int, default=3)
    p.add_argument("--budget", type=int, default=8, help="max_num_batched_tokens")
    p.add_argument("--max-batch-size", type=int, default=4, help="Triton max_batch_size")
    p.add_argument(
        "--delays", type=float, nargs="+", default=[0, 1, 2, 3, 4], help="max_queue_delay(ms)"
    )
    args = p.parse_args(argv)
    show("static", run_static(PAPER_REQS, args.max_num_seqs, args.budget))
    show("continuous", run_continuous(PAPER_REQS, args.max_num_seqs, args.budget))
    arrivals = [0.0, 1.0, 2.0, 3.0]
    print("[dynamic batching] 도착 0, 1, 2, 3 ms, 실행 4 + 1·n ms")
    print("delay  batch          mean latency  last")
    for d in args.delays:
        b = dynamic_batching(arrivals, args.max_batch_size, d, linear_exec_ms())
        lat = latencies(arrivals, b)
        groups = " / ".join("".join("ABCD"[k] for k in x.members) for x in b)
        print(f"{d:>5g}  {groups:<14} {sum(lat) / len(lat):>12.2f}  {b[-1].end:>4g}")


if __name__ == "__main__":
    main()
