"""lesson 07 과제의 답을 코드로 확인한다. lesson 폴더에서 `uv run python -m solutions.check`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import prom_metrics as P

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
SLO = {"ttft": 50.0, "tpot": 25.0}  # 글 A의 goodput 조건(ms)
FINE_E2E_EDGES = (
    0.25,
    0.275,
    0.3,
    0.325,
    0.35,
    float("inf"),
)  # 과제 2에서 촘촘하게 다시 나눈 경계(초)


def gpu() -> tuple[list[P.LoadRow], P.Samples, P.Samples]:
    """GPU 기록 한 벌: 요청별 client 줄, 부하 뒤 /metrics, 부하 전 /metrics."""
    rows, _ = P.read_load((LOG_DIR / "l07-load.jsonl").read_text())
    after = P.parse_prom((LOG_DIR / "l07-after.metrics.txt").read_text())
    before = P.parse_prom((LOG_DIR / "l07-before.metrics.txt").read_text())
    return rows, after, before


def sweep_blocks(counts: range) -> dict[int, tuple[list, float]]:
    """block 수마다 (preemption 목록, goodput req/s)."""
    out = {}
    for nb in counts:
        tr = P.simulate(P.POST_REQS, nb)
        out[nb] = (tr.preemptions, round(P.goodput(P.client_timings(P.POST_REQS, tr), SLO), 2))
    return out


def server_ms(after: P.Samples, before: P.Samples, name: str) -> float:
    """histogram 하나의 평균(ms, _sum/_count)."""
    return round(P.hist_mean(after, before, name)[1] * 1e3, 2)


def exercise_1() -> None:
    """과제 1: block 수를 바꾸면 preemption과 goodput이 어떻게 바뀌나."""
    res = sweep_blocks(range(3, 11))
    for nb, (pre, good) in res.items():
        print(f"과제 1: block {nb:2d} preemption {pre or '없음'} goodput {good}")
    assert min(nb for nb, (pre, _) in res.items() if not pre) == 8
    assert res[5][0] == [(5, ["C"])] and res[6][0] == res[7][0] == [(5, ["D"])]
    assert [res[nb][1] for nb in (3, 4, 5, 6, 8)] == [8.33, 9.09, 11.11, 21.43, 33.33]


def exercise_2(rows: list[P.LoadRow], after: P.Samples, before: P.Samples) -> None:
    """과제 2: bucket 경계가 성기면 분위가 얼마나 빗나가나."""
    e2e_s = [r.e2e_ms / 1e3 for r in rows]
    true = [round(float(np.percentile(e2e_s, q)) * 1e3, 2) for q in (50, 99)]
    name = "vllm:e2e_request_latency_seconds"
    coarse = P.diff_hist(P.histogram(after, name), P.histogram(before, name))
    fine = [(le, float(c)) for le, c in P.bucketize(e2e_s, FINE_E2E_EDGES)]
    est = [
        [round(P.histogram_quantile(q, h) * 1e3, 2) for q in (0.5, 0.99)] for h in (coarse, fine)
    ]
    queue_name = "vllm:request_queue_time_seconds"
    queue = P.diff_hist(P.histogram(after, queue_name), P.histogram(before, queue_name))
    queue_p50 = round(P.histogram_quantile(0.5, queue) * 1e3, 2)
    print(f"과제 2: E2EL 실제 {true}, 기본 경계 {est[0]}, 25 ms 경계 {est[1]}")
    print(f"        queue 평균 {server_ms(after, before, queue_name)} ms, p50 보간 {queue_p50} ms")
    assert true == [294.06, 312.79]
    assert est == [[200.0, 492.0], [291.67, 324.0]]
    assert (server_ms(after, before, queue_name), queue_p50) == (0.75, 150.0)


def exercise_3(after: P.Samples, before: P.Samples) -> None:
    """과제 3: server 구간으로 TTFT와 E2EL을 나누면."""
    span = {
        k: server_ms(after, before, f"vllm:request_{k}_time_seconds")
        for k in ("queue", "prefill", "decode", "inference")
    }
    ttft = server_ms(after, before, "vllm:time_to_first_token_seconds")
    e2el = server_ms(after, before, "vllm:e2e_request_latency_seconds")
    outside_ttft = round(ttft - span["queue"] - span["prefill"], 2)
    outside_e2el = round(e2el - span["queue"] - span["inference"], 2)
    print(f"과제 3: {span}, TTFT {ttft}, E2EL {e2el}, 엔진 바깥 {outside_ttft} / {outside_e2el}")
    assert span == {"queue": 0.75, "prefill": 45.95, "decode": 240.42, "inference": 286.37}
    assert round(span["prefill"] + span["decode"], 2) == span["inference"]
    assert (outside_ttft, outside_e2el) == (7.42, 7.26)
    # client와 server의 평균 차이: TTFT 56.94 - 54.12, E2EL 296.58 - 294.38.
    assert (round(56.94 - ttft, 2), round(296.58 - e2el, 2)) == (2.82, 2.2)


def exercise_4(rows: list[P.LoadRow], after: P.Samples, before: P.Samples) -> None:
    """과제 4: 멈춤은 TPOT, max ITL, ITL histogram의 어디에 남나."""
    max_itl = np.array([r.max_itl_ms for r in rows])
    name = "vllm:inter_token_latency_seconds"
    itl = P.diff_hist(P.histogram(after, name), P.histogram(before, name))
    over_10 = int(itl[-1][1] - itl[0][1])
    p99 = round(P.histogram_quantile(0.99, itl) * 1e3, 2)
    model = P.one_stall(64, base_ms=3.5, stall_ms=30.0)
    model_p99 = round(float(np.percentile(model.itl, 99)), 2)
    print(
        f"과제 4: max ITL > 10 ms 요청 {(max_itl > 10).sum()}개, 중앙값 {np.median(max_itl):.2f} ms"
    )
    print(f"        ITL > 10 ms 표본 {over_10}/{int(itl[-1][1])}, p99 보간 {p99} ms")
    print(f"        모형 TPOT {model.tpot:.2f} ms, P99 ITL {model_p99} ms")
    assert (int((max_itl > 10).sum()), round(float(np.median(max_itl)), 2)) == (22, 20.48)
    assert (over_10, p99) == (34, 24.83)
    assert (round(model.tpot, 2), model_p99) == (3.92, 13.57)


def main() -> None:
    """과제마다 답을 계산해 출력하고, answers.md의 값과 같은지 assert로 확인한다."""
    rows, after, before = gpu()
    exercise_1()
    exercise_2(rows, after, before)
    exercise_3(after, before)
    exercise_4(rows, after, before)
    print("모두 맞다")


if __name__ == "__main__":
    main()
