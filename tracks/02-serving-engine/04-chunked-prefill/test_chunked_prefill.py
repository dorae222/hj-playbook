"""chunked prefill 모형이 글의 표와 같은 batch, 조각, 시간을 내는지 본다.

짝이 되는 글
- 「긴 prompt를 잘라 넣으면 decode는 무엇을 얻을까?」(Chunked Prefill 읽기 1/4)와 이어지는 편의
  budget sweep, Query-Key 쌍 표
- 「P/D 분리는 처리량을 늘리지 않는다: 그럼 언제 쓸까?」의 가장 긴 ITL 표

GPU 기록(logs/)의 decode token 간격과 긴 prompt의 TTFT도 함께 지킨다.
"""

import json
import re
import statistics
from pathlib import Path

import pytest
from chunked_prefill import (
    POST_REQS,
    attention_work,
    max_itl_ms,
    prefill_steps,
    simulate,
    stalls,
    token_gaps_ms,
)
from run import main as run_main
from solutions.check import main as check_main


def test_budget_24_table():
    run = simulate(POST_REQS, 24)
    # 글의 [max_num_batched_tokens=24] 표 앞 4 step: C의 prompt 20이 step 2에 통째로 들어가 total 22.
    assert [s.scheduled for s in run.steps[:4]] == [
        {"A": 3, "B": 3},
        {"A": 1, "B": 1, "C": 20},
        {"A": 1, "B": 1, "C": 1, "D": 4},
        {"A": 1, "B": 1, "C": 1, "D": 1},
    ]
    assert [s.total for s in run.steps[:4]] == [6, 22, 7, 4]
    # 글: step 4에 C가 끝난다.
    assert run.steps[3].finished == ["C"]


def test_budget_8_table():
    run = simulate(POST_REQS, 8)
    # 글의 [max_num_batched_tokens=8] 표 8 step 전체.
    assert [s.scheduled for s in run.steps] == [
        {"A": 3, "B": 3},
        {"A": 1, "B": 1, "C": 6},
        {"A": 1, "B": 1, "C": 6},
        {"A": 1, "B": 1, "C": 6},
        {"A": 1, "B": 1, "C": 2, "D": 4},
        {"A": 1, "B": 1, "C": 1, "D": 1},
        {"A": 1, "B": 1, "C": 1, "D": 1},
        {"A": 1, "B": 1},
    ]
    # 글: C가 남은 budget 6을 다 가져가 D는 step 3과 4의 waiting 열에 남는다.
    assert [s.waiting for s in run.steps[1:5]] == [[], ["D"], ["D"], []]
    # 글: prompt 조각의 중간 step(2~4)에서는 C가 token을 받지 않는다.
    assert [s.sampled for s in run.steps[1:5]] == [
        ["A", "B"],
        ["A", "B"],
        ["A", "B"],
        ["A", "B", "C", "D"],
    ]
    # 글: C의 prompt는 6, 6, 6, 2로 나뉜다.
    assert run.chunks("C") == [6, 6, 6, 2]


def test_first_token_and_finish():
    r24, r8 = simulate(POST_REQS, 24), simulate(POST_REQS, 8)
    # 글의 "요청별 (첫 token을 받은 step, 끝난 step)" 표.
    assert {n: (r24.first_token[n], r24.finish[n]) for n in "ABCD"} == {
        "A": (1, 8),
        "B": (1, 8),
        "C": (2, 4),
        "D": (3, 5),
    }
    assert {n: (r8.first_token[n], r8.finish[n]) for n in "ABCD"} == {
        "A": (1, 8),
        "B": (1, 8),
        "C": (5, 7),
        "D": (5, 7),
    }


def test_totals_same_peak_differs():
    r24, r8 = simulate(POST_REQS, 24), simulate(POST_REQS, 8)
    # 글: 두 설정 모두 8 step, 계산한 token의 합 48. chunked prefill은 계산을 줄이지 않고 펴 놓는다.
    assert (len(r24.steps), r24.total_tokens()) == (8, 48)
    assert (len(r8.steps), r8.total_tokens()) == (8, 48)
    # 글: 한 step의 최대는 22 대 8.
    assert (r24.max_step_tokens(), r8.max_step_tokens()) == (22, 8)
    # 글: C가 첫 token을 받는 step까지 batch가 계산한 token은 28 대 38.
    assert (r24.tokens_until_first("C"), r8.tokens_until_first("C")) == (28, 38)


def test_no_chunking_same_as_budget_24():
    # 글 그림 1의 설명: (a)는 chunked prefill을 끄고 budget 24로 돌린 결과이고, 켜고 돌려도 같다.
    off = simulate(POST_REQS, 24, chunked=False)
    on = simulate(POST_REQS, 24)
    assert [s.scheduled for s in off.steps] == [s.scheduled for s in on.steps]


@pytest.mark.parametrize(
    ("budget", "chunks", "steps", "c_first", "d_first", "peak"),
    [
        # 글의 budget sweep 표(L = 20, n = 2). 열: C의 chunk, step 수, C 첫 token, D 첫 token, 한 step의 최대.
        (6, [4, 4, 4, 4, 4], 5, 6, 8, 6),
        (8, [6, 6, 6, 2], 4, 5, 5, 8),
        (12, [10, 10], 2, 3, 4, 12),
        (16, [14, 6], 2, 3, 3, 16),
        (22, [20], 1, 2, 3, 22),
        (24, [20], 1, 2, 3, 22),
    ],
)
def test_budget_sweep(budget, chunks, steps, c_first, d_first, peak):
    run = simulate(POST_REQS, budget)
    assert run.chunks("C") == chunks
    # 글: step 수 열과 ceil(L/(B-n)) 열이 모든 줄에서 같다.
    assert len(chunks) == steps == prefill_steps(20, budget, 2)
    assert run.first_token["C"] == c_first
    assert run.first_token["D"] == d_first
    # 글: 한 step의 최대는 budget 22까지 budget과 같은 값으로 오른다.
    assert run.max_step_tokens() == peak


def test_prefill_steps_needs_room():
    # budget이 decode 몫보다 작거나 같으면 prompt가 들어갈 자리가 없다. 식이 0으로 나누지 않게 막는다.
    with pytest.raises(ValueError):
        prefill_steps(20, 2, 2)


@pytest.mark.parametrize(
    ("chunks", "pairs", "reread"),
    [
        # 글의 "prompt 20 token을 나누는 방법별 Attention의 일" 표.
        ([20], [210], [0]),
        ([10, 10], [55, 155], [0, 10]),
        ([6, 6, 6, 2], [21, 57, 93, 39], [0, 6, 12, 18]),
    ],
)
def test_attention_work(chunks, pairs, reread):
    work = attention_work(chunks)
    assert [w.qk_pairs for w in work] == pairs
    assert [w.reread_kv for w in work] == reread
    # 글: Query-Key 쌍의 합은 어떻게 나눠도 L(L+1)/2 = 210이다.
    assert sum(pairs) == 20 * 21 // 2 == 210


def test_reread_sum_for_four_chunks():
    # 글: 6 6 6 2에서 다시 읽는 KV의 합은 6×3 + 6×2 + 6×1 = 36(Sarathi-Serve 4.3절의 셈).
    assert sum(w.reread_kv for w in attention_work([6, 6, 6, 2])) == 36 == 6 * 3 + 6 * 2 + 6 * 1


@pytest.mark.parametrize(
    ("prompt", "mixed", "chunk512"),
    [
        # P/D 분리 글의 [3] 표: A의 가장 긴 ITL(ms), 섞어 쓰기와 chunked prefill 512.
        (200, 30, 30),
        (1000, 70, 46),
        (4000, 220, 46),
        (10000, 520, 46),
    ],
)
def test_max_itl(prompt, mixed, chunk512):
    assert max_itl_ms(prompt) == pytest.approx(mixed)
    # 글은 ms 정수로 반올림해 적었다(20 + 0.05 × 512 = 45.6 -> 46).
    assert round(max_itl_ms(prompt, 512)) == chunk512


def test_run_prints_tables(capsys):
    # run.py가 글의 두 budget(24와 8) 표를 끝까지 내는지 본다.
    run_main([])
    out = capsys.readouterr().out
    assert "전체 8 step, 합 48, 최대 22, C 첫 token까지 28 token" in out
    assert "전체 8 step, 합 48, 최대 8, C 첫 token까지 38 token" in out


def test_no_chunk_rejects_long_prompt():
    # chunked prefill을 끄면 budget보다 긴 prompt(C의 20)는 들어갈 step이 없다. 무한 반복 대신 막는다.
    with pytest.raises(ValueError):
        simulate(POST_REQS, 8, chunked=False)


def test_gap_helpers():
    # token 시각을 간격으로 바꾸고, 10 ms를 넘는 간격만 고른다(노트북 Step 6과 과제 4가 쓴다).
    gaps = token_gaps_ms([0.0, 2.5, 5.0, 30.0])
    assert gaps == [2.5, 2.5, 25.0]
    assert stalls(gaps) == [(2, 25.0)]


LOGS = Path(__file__).resolve().parent / "logs"


@pytest.mark.parametrize(
    ("budget", "max_gap", "n_stalls", "ttft_lo", "ttft_hi", "blocks"),
    [
        # GPU 기록(README·노트북 Step 6의 표). budget 512는 긴 prompt 하나가 15번 끼어들어 각 26 ms 이하.
        (512, 26.39, 30, 284.23, 297.81, 856),
        # budget 8192는 긴 prompt를 한 step에 통째로 넣어 decode가 한 번에 211 ms를 멈춘다.
        (8192, 211.42, 2, 219.55, 223.50, 840),
    ],
)
def test_gpu_log(budget, max_gap, n_stalls, ttft_lo, ttft_hi, blocks):
    rows = [json.loads(x) for x in (LOGS / f"l04-budget{budget}.jsonl").read_text().splitlines()]
    gaps = token_gaps_ms(rows[0]["chunk_ms"])
    assert max(gaps) == pytest.approx(max_gap, abs=0.01)
    assert len(stalls(gaps)) == n_stalls
    # 끼어들지 않은 step의 간격은 두 설정이 같다(중앙값 2.5 ms 안팎).
    assert statistics.median(gaps) == pytest.approx(2.5, abs=0.05)
    ttft = [r["ttft_ms"] for r in rows if r["mode"] == "long"]
    # 긴 prompt 7,680 token의 TTFT: 잘라 넣으면 284~298 ms, 통째로 넣으면 220~224 ms.
    assert min(ttft) == pytest.approx(ttft_lo, abs=0.01)
    assert max(ttft) == pytest.approx(ttft_hi, abs=0.01)
    log = (LOGS / f"l04-budget{budget}.server-excerpt.log").read_text()
    assert f"max_num_batched_tokens={budget}" in log
    assert int(re.search(r"Extended KV cache to (\d+) blocks", log).group(1)) == blocks


def test_solutions_check(capsys):
    # 과제 답(solutions/answers.md)의 숫자가 코드와 어긋나지 않는지 본다.
    check_main()
    assert "모두 맞다" in capsys.readouterr().out
