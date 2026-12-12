"""static, continuous, dynamic batching 모형이 글의 표와 같은 순서와 시간을 내는지 본다.

글 둘을 짝으로 한다.
- 「batch를 step마다 다시 짜면 누가 덜 기다릴까?」: 요청 A~D, max_num_seqs=3, max_num_batched_tokens=8
- Triton dynamic batching 글: 요청 A~D가 0, 1, 2, 3 ms에 도착, 실행 시간 4 + 1·n ms, max_batch_size 4
GPU 기록(logs/)의 요약 숫자도 함께 지킨다.
"""

import json
import re
import statistics
from pathlib import Path

import pytest
from batching import (
    PAPER_REQS,
    dynamic_batching,
    latencies,
    linear_exec_ms,
    run_continuous,
    run_static,
)
from run import main as run_main
from solutions.check import main as check_main


def test_continuous_schedule_matches_post():
    r = run_continuous(PAPER_REQS, max_num_seqs=3, budget=8)
    # 글의 표: step마다 요청별로 계산한 token 수. step 1에서 B의 prompt 3개 중 2개만 들어간다(budget 8).
    assert [s.scheduled for s in r.steps] == [
        {"A": 6, "B": 2},
        {"A": 1, "B": 1, "C": 6},
        {"A": 1, "B": 1, "C": 1},
        {"A": 1, "C": 1, "D": 4},
        {"A": 1, "C": 1, "D": 1},
        {"A": 1, "D": 1},
    ]
    # 글: step 3에 B가 끝나고, D는 자리(max_num_seqs=3)가 없어 기다린다.
    assert r.steps[2].finished == ["B"]
    assert r.steps[2].waiting == ["D"]
    # 글: step 5에 C, step 6에 A와 D가 끝난다.
    assert r.steps[4].finished == ["C"]
    assert sorted(r.steps[5].finished) == ["A", "D"]


def test_first_token_and_finish():
    cont = run_continuous(PAPER_REQS, 3, 8)
    stat = run_static(PAPER_REQS, 3, 8)
    # 글의 표 (첫 token step, 끝난 step): static은 C (7, 10), D (8, 10), continuous는 C (2, 5), D (4, 6).
    assert {n: (stat.first_token[n], stat.finish[n]) for n in "ABCD"} == {
        "A": (1, 6),
        "B": (2, 3),
        "C": (7, 10),
        "D": (8, 10),
    }
    assert {n: (cont.first_token[n], cont.finish[n]) for n in "ABCD"} == {
        "A": (1, 6),
        "B": (2, 3),
        "C": (2, 5),
        "D": (4, 6),
    }


def test_summary_numbers():
    cont = run_continuous(PAPER_REQS, 3, 8)
    stat = run_static(PAPER_REQS, 3, 8)
    # 글: static은 10 step, 기다린 step 합 11, step당 요청 1.70개.
    assert len(stat.steps) == 10
    assert stat.wait_sum(PAPER_REQS) == 11
    assert round(stat.requests_per_step(), 2) == 1.70
    # 글: continuous는 6 step, 기다린 step 합 2, step당 요청 2.67개.
    assert len(cont.steps) == 6
    assert cont.wait_sum(PAPER_REQS) == 2
    assert round(cont.requests_per_step(), 2) == 2.67


def test_static_does_not_admit_mid_batch():
    stat = run_static(PAPER_REQS, 3, 8)
    # 글: static에서는 A가 혼자 도는 step 4~6에도 C와 D가 들어오지 못한다.
    for s in stat.steps[3:6]:
        assert s.scheduled == {"A": 1}
        assert s.waiting == ["C", "D"]


ARRIVALS = [0.0, 1.0, 2.0, 3.0]


def test_no_batching():
    b = dynamic_batching(ARRIVALS, max_batch_size=1, max_queue_delay=0, exec_ms=linear_exec_ms())
    lat = latencies(ARRIVALS, b)
    # 글: batching이 없으면 latency 5 / 9 / 13 / 17 ms, GPU 20 ms, 평균 11.00, 마지막 20 ms.
    assert lat == [5, 9, 13, 17]
    assert sum(x.end - x.start for x in b) == 20
    assert sum(lat) / 4 == 11.0
    assert b[-1].end == 20


@pytest.mark.parametrize(
    ("delay", "groups", "mean", "last"),
    [
        # 글의 delay 표: 0 ms -> A / BCD, 평균 8.75, 마지막 12.
        (0, [(0,), (1, 2, 3)], 8.75, 12),
        # 1 ms -> AB / CD, 8.50, 13.
        (1, [(0, 1), (2, 3)], 8.50, 13),
        # 2 ms -> ABC / D, 8.75, 14.
        (2, [(0, 1, 2), (3,)], 8.75, 14),
        # 3 ms와 4 ms -> ABCD 한 번, 9.50, 11. 4 ms는 D가 3 ms에 와서 batch가 차므로 3 ms와 같다.
        (3, [(0, 1, 2, 3)], 9.50, 11),
        (4, [(0, 1, 2, 3)], 9.50, 11),
    ],
)
def test_delay_sweep(delay, groups, mean, last):
    b = dynamic_batching(ARRIVALS, 4, delay, linear_exec_ms())
    lat = latencies(ARRIVALS, b)
    # 글: delay를 늘리면 batch가 커지지만 평균 latency가 줄기만 하지는 않는다.
    assert [x.members for x in b] == groups
    assert sum(lat) / 4 == mean
    assert b[-1].end == last


def test_delay_three_details():
    b = dynamic_batching(ARRIVALS, 4, 3, linear_exec_ms())
    # 글: delay 3이면 3~11 ms에 ABCD를 한 번 실행하고 latency는 11 / 10 / 9 / 8, GPU 시간은 8 ms다.
    assert (b[0].start, b[0].end) == (3, 11)
    assert latencies(ARRIVALS, b) == [11, 10, 9, 8]
    assert b[0].end - b[0].start == 8


def test_sparse_arrivals_only_pay_delay():
    sparse = [0.0, 10.0, 20.0, 30.0]
    # 글: 요청이 10 ms 간격으로 오면 함께 묶일 요청이 없어 delay만큼 latency가 는다(5 -> 8 ms).
    assert latencies(sparse, dynamic_batching(sparse, 4, 0, linear_exec_ms())) == [5, 5, 5, 5]
    assert latencies(sparse, dynamic_batching(sparse, 4, 3, linear_exec_ms())) == [8, 8, 8, 8]


def test_run_prints_tables(capsys):
    # run.py가 글의 두 표(static 10 step, continuous 6 step)와 dynamic batching 표를 내는지 본다.
    run_main([])
    out = capsys.readouterr().out
    assert "10 step, 기다린 step 합 11, step당 요청 1.70" in out
    assert "6 step, 기다린 step 합 2, step당 요청 2.67" in out
    assert "[dynamic batching]" in out


LOGS = Path(__file__).resolve().parent / "logs"


@pytest.mark.parametrize(
    ("seqs", "ttft_ms", "req_per_s", "blocks"),
    [(1, 10270.64, 3.07, 968), (8, 1582.35, 18.04, 960), (64, 199.09, 56.11, 936)],
)
def test_gpu_log(seqs, ttft_ms, req_per_s, blocks):
    # GPU 기록(README·노트북 Step 6의 표): 같은 요청 64개를 max_num_seqs만 바꿔 보낸 결과.
    rows = [json.loads(x) for x in (LOGS / f"l03-seqs{seqs}.jsonl").read_text().splitlines()]
    load = [r for r in rows if r["mode"] == "load"]
    total = next(r for r in rows if r["mode"] == "load_total")
    assert len(load) == 64
    # 자리가 적을수록 요청이 앞 요청을 기다려 TTFT 중앙값이 커지고 처리량은 준다.
    assert statistics.median(r["ttft_ms"] for r in load) == pytest.approx(ttft_ms, abs=0.01)
    assert total["req_per_s"] == pytest.approx(req_per_s, abs=0.01)
    # max_num_seqs가 크면 CUDA graph가 커져 KV cache block이 조금 준다(968 -> 936).
    log = (LOGS / f"l03-seqs{seqs}.server-excerpt.log").read_text()
    assert int(re.search(r"Extended KV cache to (\d+) blocks", log).group(1)) == blocks


def test_solutions_check(capsys):
    # 과제 답(solutions/answers.md)의 숫자가 코드와 어긋나지 않는지 본다.
    check_main()
    assert "모두 맞다" in capsys.readouterr().out
