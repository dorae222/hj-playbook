"""prom_metrics.py가 글의 숫자를 그대로 내는지 지킨다.

글 A: 「preemption 한 번은 benchmark 결과의 어디에 남을까?」(vLLM 지표와 벤치마크 읽기 1/4)
글 B: 「성능 지표와 benchmark - TTFT·TPOT·ITL·Goodput」(같은 시리즈의 원본. E2EL, throughput, bucket,
      멈춤 표, 묶여 오는 chunk, 두 번째 SLO)
ms 값은 모두 1 step = 20 ms로 놓은 모형의 값이다. 맨 아래 GPU 기록 테스트만 logs/의 실제 값이다.
"""

import math
import re
from pathlib import Path

import numpy as np
import prom_metrics as P
import pytest
from run import main as run_main
from solutions.check import main as check_main


@pytest.fixture(scope="module")
def runs() -> dict[int, tuple[P.Trace, list[P.ClientTiming]]]:
    out = {}
    for nb in (16, 6):
        tr = P.simulate(P.POST_REQS, nb)
        out[nb] = (tr, P.client_timings(P.POST_REQS, tr))
    return out


def _row(t: P.ClientTiming) -> tuple:
    return (t.sent_ms, list(t.chunk_ms), t.ttft, t.itl, t.tpot, t.e2el)


# ---------------------------------------------------------------- 스케줄러


def test_preemption_only_with_6_blocks(runs) -> None:
    # 글 A: block 16개면 preemption이 없고, 6개면 step 5에 D가 밀려난다.
    assert runs[16][0].preemptions == []
    assert runs[6][0].preemptions == [(5, ["D"])]


def test_d_scheduled_twice(runs) -> None:
    # 글 A: D는 SCHEDULED가 두 번 찍힌다(step 4 시작 60 ms, step 6 시작 100 ms).
    assert runs[16][0].scheduled_steps["D"] == [4]
    assert runs[6][0].scheduled_steps["D"] == [4, 6]


# ---------------------------------------------------------------- 요청별 client 지표


def test_per_request_16_blocks(runs) -> None:
    # 글 A의 첫 표: sent, token 도착 시각, TTFT, ITL, TPOT, E2EL.
    rows = [_row(t) for t in runs[16][1]]
    assert rows == [
        (0, [20, 40, 60, 80, 100, 120], 20, [20] * 5, 20.0, 120),
        (0, [40, 60], 40, [20], 20.0, 60),
        (20, [40, 60, 80, 100], 20, [20] * 3, 20.0, 80),
        (40, [80, 100, 120], 40, [20, 20], 20.0, 80),
    ]


def test_per_request_6_blocks_only_d_changes(runs) -> None:
    # 글 A의 둘째 표: D만 달라진다. ITL에 40 ms 표본이 생기고 TPOT 20 -> 30, E2EL 80 -> 100, TTFT는 그대로 40.
    six, sixteen = runs[6][1], runs[16][1]
    assert [_row(t) for t in six[:3]] == [_row(t) for t in sixteen[:3]]
    assert _row(six[3]) == (40, [80, 120, 140], 40, [40, 20], 30.0, 100)


def test_tpot_quiz_example() -> None:
    # 글 B의 퀴즈: 40 ms에 보내 80, 120, 140 ms에 받으면 TPOT = (100 - 40) / (3 - 1) = 30.
    t = P.ClientTiming("D", 40, (80, 120, 140))
    assert (t.ttft, t.e2el, t.tpot) == (40, 100, 30)


def test_server_spans_for_d(runs) -> None:
    # 글 A: queue 20, prefill 20, decode 60, inference 80, inter-token 40 20, time_per_output_token 30.0.
    # 첫 SCHEDULED까지만 queue로 세므로 preemption 뒤 다시 계산한 시간은 decode에 들어간다.
    tr = runs[6][0]
    scheduled = [(s - 1) * P.STEP_MS for s in tr.scheduled_steps["D"]]
    tokens = [s * P.STEP_MS for s in tr.token_steps["D"]]
    assert (scheduled, tokens) == ([60, 100], [80, 120, 140])
    sp = P.server_spans(40, scheduled, tokens)
    assert (sp.queue, sp.prefill, sp.decode, sp.inference) == (20, 20, 60, 80)
    assert (sp.inter_token, sp.time_per_output_token) == ([40, 20], 30.0)


# ---------------------------------------------------------------- 집계


def _table(timings) -> dict[str, tuple]:
    return {
        k: (a.n, round(a.mean, 2), round(a.median, 2), round(a.p99, 2))
        for k, a in P.summarize(timings).items()
    }


def test_aggregate_16_blocks(runs) -> None:
    # 글 A, B: n은 TTFT·TPOT·E2EL이 요청 수 4, ITL이 간격 수 11. E2EL 85.00 / 80.00 / 118.80.
    assert _table(runs[16][1]) == {
        "TTFT": (4, 30.0, 30.0, 40.0),
        "TPOT": (4, 20.0, 20.0, 20.0),
        "ITL": (11, 20.0, 20.0, 20.0),
        "E2EL": (4, 85.0, 80.0, 118.8),
    }


def test_aggregate_6_blocks(runs) -> None:
    # 글 A, B: TTFT 줄과 중앙값은 그대로, TPOT 22.50 / 29.70, ITL 21.82 / 38.00, E2EL 90 / 90 / 119.40.
    assert _table(runs[6][1]) == {
        "TTFT": (4, 30.0, 30.0, 40.0),
        "TPOT": (4, 22.5, 20.0, 29.7),
        "ITL": (11, 21.82, 20.0, 38.0),
        "E2EL": (4, 90.0, 90.0, 119.4),
    }


def test_duration_and_throughput(runs) -> None:
    # 글 B: 120 ms에 33.33 req/s, 125.00 tok/s. 140 ms에 28.57 req/s, 107.14 tok/s.
    got = {
        nb: (P.duration_ms(tm), *(round(x, 2) for x in P.throughput(tm)))
        for nb, (_, tm) in runs.items()
    }
    assert got == {16: (120, 33.33, 125.0), 6: (140, 28.57, 107.14)}


# ---------------------------------------------------------------- goodput


@pytest.mark.parametrize(
    ("nb", "slo", "good", "rate"),
    [
        (16, {"ttft": 50, "tpot": 25}, [True, True, True, True], 33.33),
        (16, {"ttft": 30, "tpot": 25}, [True, False, True, False], 16.67),
        (6, {"ttft": 50, "tpot": 25}, [True, True, True, False], 21.43),
        (6, {"ttft": 30, "tpot": 25}, [True, False, True, False], 14.29),
    ],
)
def test_goodput_table(runs, nb, slo, good, rate) -> None:
    # 글 A(ttft:50 tpot:25 두 줄)와 글 B(ttft:30 두 줄). block 6개면 D는 TPOT 30 > 25라 빠진다.
    tm = runs[nb][1]
    assert P.good_requests(tm, slo) == good
    assert round(P.goodput(tm, slo), 2) == rate


def test_goodput_rejects_itl() -> None:
    # 글 B: --goodput이 받는 이름은 ttft, tpot, e2el 셋이고 itl은 받지 않는다(serve.py 1517행).
    with pytest.raises(ValueError):
        P.goodput([P.ClientTiming("x", 0, (1, 2))], {"itl": 10})


def test_single_token_tpot_is_zero() -> None:
    # 글 B: 출력이 token 1개 이하면 TPOT가 0으로 들어가 TPOT 조건을 늘 통과한다.
    t = P.ClientTiming("one", 0, (500,))
    assert t.tpot == 0.0
    assert P.good_requests([t], {"tpot": 1}) == [True]


# ---------------------------------------------------------------- bucket, 멈춤, 묶인 chunk


def test_itl_samples_in_default_buckets(runs) -> None:
    # 글 B: block 6개의 ITL 표본 11개를 기본 경계에 담으면 le=0.01: 0, 0.025: 10, 0.05~0.1: 11.
    itl_s = [x / 1e3 for t in runs[6][1] for x in t.itl]
    assert [c for _, c in P.bucketize(itl_s, P.ITL_BUCKETS_HEAD)] == [0, 10, 11, 11, 11]


@pytest.mark.parametrize(
    ("n", "samples", "tpot", "p99", "p999"),
    [
        (3, 2, 30.00, 39.80, 39.98),
        (16, 15, 21.33, 37.20, 39.72),
        (64, 63, 20.32, 27.60, 38.76),
        (256, 255, 20.08, 20.00, 34.92),
    ],
)
def test_one_stall_fades(n, samples, tpot, p99, p999) -> None:
    # 글 B의 멈춤 표: 40 ms 멈춤 한 번은 N이 커질수록 TPOT(20 + 20/(N-1))와 P99 ITL에서 사라진다.
    t = P.one_stall(n)
    assert len(t.itl) == samples and max(t.itl) == 40.0
    assert round(t.tpot, 2) == tpot
    assert round(float(np.percentile(t.itl, 99)), 2) == p99
    assert round(float(np.percentile(t.itl, 99.9)), 2) == p999


def test_bundled_chunk_splits_itl_and_tpot() -> None:
    # 글 B: token 5개가 100~180 ms에 오는데 둘째 chunk에 3개가 묶이면 ITL은 [40, 40], TPOT는 그대로 20.
    each = P.ClientTiming("each", 0, (100, 120, 140, 160, 180))
    bundled = P.ClientTiming("bundled", 0, (100, 140, 180), (1, 3, 1))
    assert (each.itl, each.tpot) == ([20, 20, 20, 20], 20.0)
    assert (bundled.itl, bundled.tpot) == ([40, 40], 20.0)


# ---------------------------------------------------------------- Prometheus text

PROM_BEFORE = """# HELP vllm:inter_token_latency_seconds Histogram of inter-token latency in seconds.
# TYPE vllm:inter_token_latency_seconds histogram
vllm:inter_token_latency_seconds_bucket{le="0.01",model_name="m"} 1.0
vllm:inter_token_latency_seconds_bucket{le="0.025",model_name="m"} 3.0
vllm:inter_token_latency_seconds_bucket{le="0.05",model_name="m"} 4.0
vllm:inter_token_latency_seconds_bucket{le="+Inf",model_name="m"} 4.0
vllm:num_requests_running{model_name="m"} 0.0
"""
PROM_AFTER = (
    PROM_BEFORE.replace('"0.025",model_name="m"} 3.0', '"0.025",model_name="m"} 13.0')
    .replace('"0.05",model_name="m"} 4.0', '"0.05",model_name="m"} 15.0')
    .replace('"+Inf",model_name="m"} 4.0', '"+Inf",model_name="m"} 15.0')
)


def test_parse_prom_reads_samples_only() -> None:
    # 주석 줄은 건너뛰고, label은 정렬해 열쇠로 쓴다. +Inf도 숫자로 읽힌다.
    s = P.parse_prom(PROM_BEFORE)
    assert s[("vllm:num_requests_running", (("model_name", "m"),))] == 0.0
    assert P.histogram(s, "vllm:inter_token_latency_seconds")[-1] == (math.inf, 4.0)


def test_diff_gives_this_load_only() -> None:
    # 누적 counter라 두 장의 차이가 이번 부하의 histogram이다. 글 B의 bucket(0, 10, 11, 11)과 같은 모양이 된다.
    name = "vllm:inter_token_latency_seconds"
    h = P.diff_hist(
        P.histogram(P.parse_prom(PROM_AFTER), name), P.histogram(P.parse_prom(PROM_BEFORE), name)
    )
    assert [c for _, c in h] == [0, 10, 11, 11]


def test_histogram_quantile_interpolates_inside_bucket() -> None:
    # bucket 안을 선형 보간한다: 0.99 × 11 = 10.89번째 표본은 (0.025, 0.05] bucket의 89% 지점.
    # 실제 표본은 0.040초였지만 bucket만 남아 0.04725초가 된다(글 B: bucket 안에서 어디였는지는 남지 않는다).
    buckets = [(0.01, 0.0), (0.025, 10.0), (0.05, 11.0), (math.inf, 11.0)]
    assert P.histogram_quantile(0.99, buckets) == pytest.approx(0.04725)
    assert P.histogram_quantile(0.5, buckets) == pytest.approx(
        0.01825
    )  # 5.5번째: 0.01 + 0.015 × 0.55


def test_run_prints_tables(capsys):
    # run.py가 block 16개와 6개를 끝까지 돌리고 글의 goodput 두 값을 찍는지 본다.
    run_main([])
    out = capsys.readouterr().out
    assert "preemption: [(5, ['D'])]" in out
    assert "= 33.33 req/s" in out
    assert "= 21.43 req/s" in out


# ---------------------------------------------------------------- GPU 기록(vLLM 0.34.0, Qwen3-0.6B)
# 부하: prompt 512 token, 출력 64 token 요청 32개를 동시에 8개까지(gpu/run_lesson.sh lesson_07).

LOGS = Path(__file__).parent / "logs"
PAIR_NAMES = {label: name for label, _, name in P.CLIENT_SERVER_PAIRS}


@pytest.fixture(scope="module")
def gpu() -> tuple[list[P.LoadRow], dict, P.Samples, P.Samples]:
    rows, total = P.read_load((LOGS / "l07-load.jsonl").read_text())
    before = P.parse_prom((LOGS / "l07-before.metrics.txt").read_text())
    after = P.parse_prom((LOGS / "l07-after.metrics.txt").read_text())
    return rows, total, after, before


def test_gpu_client_summary(gpu) -> None:
    # 기록의 client 합계: TTFT 평균 56.9 ms, TPOT 평균 3.80 ms, 26.84 req/s, 1,718 tok/s.
    # README와 노트북의 GPU 표가 이 값을 그대로 쓴다.
    rows, total, _, _ = gpu
    assert len(rows) == 32 and total["concurrency"] == 8
    assert round(total["mean_ttft_ms"], 1) == 56.9
    assert round(total["mean_tpot_ms"], 2) == 3.80
    assert round(total["req_per_s"], 2) == 26.84
    assert round(total["output_tok_per_s"]) == 1718
    # 처리량 = 끝난 요청 수 / 벽시계 시간. 글 B의 throughput 정의와 같다.
    assert total["req_per_s"] == pytest.approx(32 / total["wall_ms"] * 1e3)


def test_gpu_tpot_rule_matches_post(gpu) -> None:
    # 글 B의 규칙 TPOT = (E2EL - TTFT) / (출력 token - 1)이 실제 기록의 모든 줄에서 성립한다.
    rows, _, _, _ = gpu
    for r in rows:
        assert r.tpot_ms == pytest.approx((r.e2e_ms - r.ttft_ms) / (r.output_tokens - 1))
    agg = P.aggregate([r.ttft_ms for r in rows])
    assert (round(agg.median, 1), round(agg.p99, 1)) == (62.2, 88.9)


def test_gpu_client_vs_server_table(gpu) -> None:
    # client와 server의 평균은 몇 ms 안에서 맞고(server 평균은 _sum/_count라 정확하다),
    # server 분위는 bucket 보간이라 성긴 bucket에서 크게 빗나간다(글 B: bucket 안 위치는 남지 않는다).
    rows, _, after, before = gpu
    table = {r[0]: [round(x, 2) for x in r[1:]] for r in P.client_vs_server(rows, after, before)}
    assert table["TTFT"] == [56.94, 62.2, 88.89, 54.12, 60.0, 98.4]
    assert table["TPOT"] == [3.8, 3.76, 4.45, 3.82, 5.0, 9.9]
    assert table["E2EL"] == [296.58, 294.06, 312.79, 294.38, 200.0, 492.0]
    # client 평균 TTFT가 server보다 약간 크다: client 시계는 HTTP 요청을 보내기 전부터 잰다.
    assert 0 < table["TTFT"][0] - table["TTFT"][3] < 5


def test_gpu_coarse_bucket_bias(gpu) -> None:
    # E2EL 32개 가운데 24개가 첫 bucket (0, 0.3]에 들어 p50은 그 안의 2/3 지점인 0.2초로 보간된다.
    # 실제 E2EL은 모두 284~313 ms라, 평균(_sum/_count)을 함께 봐야 하는 이유가 된다.
    _, _, after, before = gpu
    h = P.diff_hist(P.histogram(after, PAIR_NAMES["E2EL"]), P.histogram(before, PAIR_NAMES["E2EL"]))
    assert h[0] == (0.3, 24.0)
    assert P.histogram_quantile(0.5, h) == pytest.approx(0.2)


def test_gpu_counters(gpu) -> None:
    # 이번 부하만의 counter 증가량: prompt 32 × 512, 출력 32 × 64, ITL 표본 32 × 63.
    # preemption은 0이다. KV cache가 54,784 token이라 동시에 8 × (512 + 64) = 4,608 token이면 넉넉하다.
    # 글 A의 preemption은 block이 모자랄 때만 생기므로, 여기서는 CPU 모형(block 6개)으로 본다.
    _, _, after, before = gpu
    assert P.counter_delta(after, before, "vllm:prompt_tokens_total") == 32 * 512
    assert P.counter_delta(after, before, "vllm:generation_tokens_total") == 32 * 64
    assert P.counter_delta(after, before, "vllm:num_preemptions_total") == 0
    assert P.counter_delta(after, before, "vllm:request_success_total") == 32
    itl_n, itl_s = P.hist_mean(after, before, "vllm:inter_token_latency_seconds")
    assert (itl_n, round(itl_s * 1e3, 2)) == (32 * 63, 3.82)
    excerpt = (LOGS / "l07.server-excerpt.log").read_text()
    kv_tokens = int(re.search(r"GPU KV cache size: ([\d,]+) tokens", excerpt)[1].replace(",", ""))
    assert kv_tokens == 54_784 and 8 * (512 + 64) < kv_tokens


def test_gpu_stall_hides_in_tpot(gpu) -> None:
    # 글 B의 멈춤 표와 같은 모양: TPOT 중앙값은 3.76 ms인데 요청별 가장 긴 ITL의 중앙값은 20.48 ms다.
    # 다른 요청의 prefill(512 token)이 decode 사이에 끼는 순간이 평균에 묻힌다.
    rows, _, after, before = gpu
    assert round(float(np.median([r.max_itl_ms for r in rows])), 2) == 20.48
    h = P.diff_hist(
        P.histogram(after, "vllm:inter_token_latency_seconds"),
        P.histogram(before, "vllm:inter_token_latency_seconds"),
    )
    assert h[0] == (0.01, 1982.0)  # 2,016개 가운데 34개만 10 ms를 넘는다


def test_run_prints_gpu_table(capsys) -> None:
    # run.py --logs가 client와 server 표, 처리량, counter를 찍는다.
    run_main(["--blocks", "6", "--logs", str(LOGS)])
    out = capsys.readouterr().out
    assert "26.84 req/s, 1718 tok/s" in out
    assert "num_preemptions_total +0" in out


def test_solutions_check(capsys):
    # 과제 답(solutions/answers.md)의 숫자가 코드와 어긋나지 않는지 본다.
    check_main()
    assert "모두 맞다" in capsys.readouterr().out
