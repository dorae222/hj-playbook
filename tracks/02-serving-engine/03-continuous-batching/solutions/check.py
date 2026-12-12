"""lesson 03 과제의 답을 코드로 확인한다. lesson 폴더에서 `uv run python -m solutions.check`."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from batching import PAPER_REQS, Req, dynamic_batching, linear_exec_ms, run_continuous, run_static

# 과제 2: 글의 요청 넷에 더하는 긴 prompt 요청(step 2 도착, prompt 20, 생성 3).
LONG_REQ = Req("E", 2, 20, 3)
# 과제 3: GPU 기록. 요청 하나는 출력 128 token이라 decode step이 127번이다(로그의 output_tokens가 128).
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
DECODE_STEPS = 127


def throughput_estimate(seqs: int) -> tuple[float, float]:
    """(자리 수 / 자리 하나를 차지하는 시간으로 어림한 req/s, 기록의 req/s)."""
    rows = [json.loads(x) for x in (LOG_DIR / f"l03-seqs{seqs}.jsonl").read_text().splitlines()]
    tpot = statistics.median(r["tpot_ms"] for r in rows if r["mode"] == "load")
    total = next(r for r in rows if r["mode"] == "load_total")
    # 요청 하나가 자리를 차지하는 시간 ≈ decode 127 step. prefill 한 step은 작아서 뺀다.
    occupy_s = tpot * DECODE_STEPS / 1e3
    return seqs / occupy_s, total["req_per_s"]


def main() -> None:
    """과제마다 답을 계산해 출력하고, answers.md의 값과 같은지 assert로 확인한다."""
    # 과제 1: 자리를 4로 늘리면 continuous는 D도 기다리지 않을까, static은 어떻게 될까.
    s4, c4 = run_static(PAPER_REQS, 4, 8), run_continuous(PAPER_REQS, 4, 8)
    print(
        f"과제 1: 자리 4, budget 8 -> static {len(s4.steps)} step(기다림 {s4.wait_sum(PAPER_REQS)}), "
        f"continuous {len(c4.steps)} step(기다림 {c4.wait_sum(PAPER_REQS)})"
    )
    # 자리를 늘리면 D는 도착한 step 3에 바로 들어간다. 남은 1 step은 B의 것이다.
    assert (len(c4.steps), c4.wait_sum(PAPER_REQS)) == (6, 1)
    assert c4.first_token["D"] == 3
    # B가 1 step 기다리는 까닭은 자리가 아니라 budget이다(step 1에 A 6 + B 2 = 8에서 잘림).
    assert c4.first_token["B"] == 2
    assert run_continuous(PAPER_REQS, 4, 16).wait_sum(PAPER_REQS) == 0
    # static은 자리를 늘려도 그대로다. step 1에 도착한 요청이 A, B 둘뿐이라 batch가 같다.
    assert (len(s4.steps), s4.wait_sum(PAPER_REQS)) == (10, 11)

    # 과제 2: 긴 prompt E가 자리를 잡으면 prompt가 네 step에 나뉘어 들어가고, 자리가 없는 D가 밀린다.
    r = run_continuous(PAPER_REQS + [LONG_REQ], 3, 8)
    e_chunks = [
        s.scheduled["E"] for s in r.steps if s.step <= r.first_token["E"] and "E" in s.scheduled
    ]
    print(
        f"과제 2: E의 prompt 조각 {e_chunks}, E의 첫 token step {r.first_token['E']}, "
        f"D의 첫 token step {r.first_token['D']}(E가 없으면 4), 전체 {len(r.steps)} step"
    )
    assert e_chunks == [6, 6, 7, 1] and r.first_token["E"] == 7
    assert r.first_token["D"] == 7 and len(r.steps) == 9

    # 과제 3: dynamic batching의 max_batch_size를 2로 줄이면 delay가 무엇을 바꾸나.
    arrivals = [0.0, 1.0, 2.0, 3.0]
    groups = {
        d: [b.members for b in dynamic_batching(arrivals, 2, float(d), linear_exec_ms())]
        for d in (0, 1)
    }
    print(f"과제 3: max_batch_size 2, delay 0 -> {groups[0]}, delay 1 -> {groups[1]}")
    assert groups[0] == [(0,), (1, 2), (3,)]
    assert groups[1] == [(0, 1), (2, 3)]

    # 과제 4: 기다리는 요청이 있으면 처리량 ≈ 자리 수 / 자리 하나를 차지하는 시간.
    for seqs in (1, 8):
        est, got = throughput_estimate(seqs)
        print(f"과제 4: max_num_seqs {seqs}: 어림 {est:.1f} req/s, 기록 {got:.1f} req/s")
        assert abs(est / got - 1) < 0.12
    print("모두 맞다")


if __name__ == "__main__":
    main()
