"""lesson 07을 CPU에서 돌려 preemption 한 번이 지표 표의 어디에 남는지 찍는다.

GPU 기록이 있으면 /metrics 두 장의 차이로 server 쪽 histogram 분위도 찍는다.
예) python run.py
    python run.py --blocks 16 8 6 --goodput ttft:50 tpot:25
    python run.py --before logs/l07-before.metrics.txt --after logs/l07-after.metrics.txt
    python run.py --logs logs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import prom_metrics as P

HIST_NAMES = (
    "vllm:time_to_first_token_seconds",
    "vllm:inter_token_latency_seconds",
    "vllm:e2e_request_latency_seconds",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """손잡이를 읽는다. argv가 None이면 명령줄을 읽는다(테스트는 빈 목록을 넘긴다)."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--blocks", type=int, nargs="+", default=[16, 6], help="KV block 수")
    p.add_argument("--goodput", nargs="+", default=["ttft:50", "tpot:25"], help="지표:ms 쌍")
    p.add_argument(
        "--stall-n", type=int, nargs="+", default=[3, 16, 64, 256], help="멈춤 표의 출력 길이"
    )
    p.add_argument("--before", type=Path, help="부하 전 /metrics 파일")
    p.add_argument("--after", type=Path, help="부하 뒤 /metrics 파일")
    p.add_argument("--logs", type=Path, help="GPU 기록 폴더(l07-load.jsonl과 /metrics 두 장)")
    return p.parse_args(argv)


def show_run(num_blocks: int, slo: dict[str, float]) -> None:
    """요청별 표, 집계 표, goodput."""
    tr = P.simulate(P.POST_REQS, num_blocks)
    tm = P.client_timings(P.POST_REQS, tr)
    print(f"\n[num_blocks={num_blocks}] preemption: {tr.preemptions or '없음'}")
    rows = [(t.name, t.sent_ms, list(t.chunk_ms), t.ttft, t.itl, t.tpot, t.e2el) for t in tm]
    print(
        pd.DataFrame(rows, columns=["req", "sent", "token_ms", "TTFT", "ITL", "TPOT", "E2EL"])
        .round(2)
        .to_string(index=False)
    )
    agg = [(k, a.n, a.mean, a.median, a.p99) for k, a in P.summarize(tm).items()]
    print(
        pd.DataFrame(agg, columns=["metric", "n", "mean", "median", "P99"])
        .round(2)
        .to_string(index=False)
    )
    req_s, tok_s = P.throughput(tm)
    good = P.good_requests(tm, slo)
    marks = " ".join(f"{t.name}:{'O' if g else 'X'}" for t, g in zip(tm, good, strict=True))
    print(
        f"throughput {req_s:.2f} req/s, {tok_s:.2f} tok/s | goodput {slo} {marks} = {P.goodput(tm, slo):.2f} req/s"
    )


def show_stall(ns: list[int]) -> None:
    """멈춤 한 번이 출력 길이에 따라 옅어지는 표."""
    rows = []
    for n in ns:
        t = P.one_stall(n)
        rows.append(
            (
                n,
                len(t.itl),
                t.tpot,
                max(t.itl),
                np.percentile(t.itl, 99),
                np.percentile(t.itl, 99.9),
            )
        )
    cols = ["N", "ITL samples", "TPOT", "max ITL", "P99 ITL", "P99.9 ITL"]
    print("\n[one 40 ms stall]")
    print(pd.DataFrame(rows, columns=cols).round(2).to_string(index=False))


def show_server(before: Path, after: Path) -> None:
    """/metrics 두 장의 차이로 histogram 분위(ms)를 찍는다."""
    b, a = P.parse_prom(before.read_text()), P.parse_prom(after.read_text())
    rows = []
    for name in HIST_NAMES:
        h = P.diff_hist(P.histogram(a, name), P.histogram(b, name))
        if not h or h[-1][1] == 0:
            continue
        q = [P.histogram_quantile(x, h) * 1e3 for x in (0.5, 0.9, 0.99)]
        rows.append((name.removeprefix("vllm:"), int(h[-1][1]), *q))
    print("\n[server histogram, after - before]")
    print(
        pd.DataFrame(rows, columns=["metric", "count", "p50 ms", "p90 ms", "p99 ms"])
        .round(1)
        .to_string(index=False)
    )


def show_gpu(logs: Path) -> None:
    """GPU 기록 한 벌(jsonl, /metrics 두 장)로 client와 server가 본 같은 부하를 나란히 찍는다."""
    rows, total = P.read_load((logs / "l07-load.jsonl").read_text())
    b = P.parse_prom((logs / "l07-before.metrics.txt").read_text())
    a = P.parse_prom((logs / "l07-after.metrics.txt").read_text())
    cols = [
        "metric",
        "client mean",
        "client p50",
        "client p99",
        "server mean",
        "hist p50",
        "hist p99",
    ]
    print(f"\n[GPU load: {len(rows)} requests, concurrency {total['concurrency']}] ms")
    print(
        pd.DataFrame(P.client_vs_server(rows, a, b), columns=cols).round(2).to_string(index=False)
    )
    itl_n, itl_s = P.hist_mean(a, b, "vllm:inter_token_latency_seconds")
    _, queue_s = P.hist_mean(a, b, "vllm:request_queue_time_seconds")
    print(
        f"throughput {total['req_per_s']:.2f} req/s, {total['output_tok_per_s']:.0f} tok/s"
        f" | server ITL {int(itl_n)} samples mean {itl_s * 1e3:.2f} ms"
        f" | queue mean {queue_s * 1e3:.2f} ms"
    )
    counters = ("num_preemptions_total", "prompt_tokens_total", "generation_tokens_total")
    print(" | ".join(f"{c} +{P.counter_delta(a, b, 'vllm:' + c):.0f}" for c in counters))


def main(argv: list[str] | None = None) -> None:
    """손잡이를 읽어 글의 표를 차례로 출력한다."""
    args = parse_args(argv)
    slo = {k: float(v) for k, v in (x.split(":") for x in args.goodput)}
    for nb in args.blocks:
        show_run(nb, slo)
    show_stall(args.stall_n)
    if args.before and args.after:
        show_server(args.before, args.after)
    if args.logs:
        show_gpu(args.logs)


if __name__ == "__main__":
    main()
