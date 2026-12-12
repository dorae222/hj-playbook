"""lesson 04 과제의 답을 코드로 확인한다. lesson 폴더에서 `uv run python -m solutions.check`."""

from __future__ import annotations

import json
import math
from pathlib import Path

from chunked_prefill import (
    POST_REQS,
    attention_work,
    max_itl_ms,
    prefill_steps,
    simulate,
    stalls,
    step_ms,
    token_gaps_ms,
)

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
# 과제 3: decode의 가장 긴 token 간격을 이 값 아래로 두고 싶다(ms).
ITL_TARGET_MS = 30.0
# 과제 3·4: 끼어드는 긴 prompt의 길이(token). 과제 3은 P/D 글의 4,000, 과제 4는 GPU 기록의 7,680.
PD_PROMPT = 4000
GPU_PROMPT = 7680


def gpu_episodes(budget: int) -> tuple[list[list[float]], list[float]]:
    """GPU 기록에서 (긴 prompt마다 decode가 겪은 긴 간격 목록, 긴 prompt의 TTFT 목록)."""
    rows = [json.loads(x) for x in (LOG_DIR / f"l04-budget{budget}.jsonl").read_text().splitlines()]
    gaps = token_gaps_ms(rows[0]["chunk_ms"])
    episodes: list[list[float]] = []
    last = -10
    for i, g in stalls(gaps):
        # 이웃한 긴 간격은 같은 긴 prompt가 만든 것이다. 떨어져 있으면 새 prompt다.
        if i - last > 3:
            episodes.append([])
        episodes[-1].append(g)
        last = i
    return episodes, [r["ttft_ms"] for r in rows if r["mode"] == "long"]


def main() -> None:
    """과제마다 답을 계산해 출력하고, answers.md의 값과 같은지 assert로 확인한다."""
    # 과제 1: budget 10이면 C의 조각과 첫 token은.
    r10, r8 = simulate(POST_REQS, 10), simulate(POST_REQS, 8)
    print(
        f"과제 1: budget 10 -> C 조각 {r10.chunks('C')}, C 첫 token step {r10.first_token['C']}, "
        f"D 첫 token step {r10.first_token['D']}, 최대 {r10.max_step_tokens()}"
    )
    assert r10.chunks("C") == [8, 8, 4] and prefill_steps(20, 10, 2) == 3
    assert (r10.first_token["C"], r10.first_token["D"]) == (4, 4)
    # budget 8보다 C, D 모두 한 step 빨라진다(5 -> 4). 대가는 한 step의 최대 10 token.
    assert (r8.first_token["C"], r8.first_token["D"]) == (5, 5)
    assert r10.total_tokens() == r8.total_tokens() == 48

    # 과제 2: chunked prefill을 끄고 budget 8이면 C의 prompt 20 token이 들어갈 step이 없다.
    try:
        simulate(POST_REQS, 8, chunked=False)
        raise AssertionError("ValueError가 나야 한다")
    except ValueError as e:
        print(f"과제 2: {e}")
    # 끈 채로 돌리려면 budget이 가장 긴 prompt + decode 둘의 몫 이상이어야 C가 step 2에 들어간다.
    assert simulate(POST_REQS, 22, chunked=False).first_token["C"] == 2

    # 과제 3: 가장 긴 ITL을 30 ms 아래로 두는 조각 크기와 그 대가.
    chunk = int((ITL_TARGET_MS - step_ms(0)) / step_ms(1, decode_ms=0))
    n = math.ceil(PD_PROMPT / chunk)
    ttft_chunked, ttft_whole = n * step_ms(chunk), step_ms(PD_PROMPT)
    print(
        f"과제 3: chunk {chunk} -> 가장 긴 ITL {max_itl_ms(PD_PROMPT, chunk):.0f} ms, "
        f"prompt 4,000은 {n} step, TTFT 어림 {ttft_chunked:.0f} ms(통째로 {ttft_whole:.0f} ms)"
    )
    assert chunk == 200 and max_itl_ms(PD_PROMPT, chunk) == ITL_TARGET_MS
    assert (n, ttft_chunked, ttft_whole) == (20, 600.0, 220.0)

    # 과제 4: GPU 기록에서 긴 간격의 합은 긴 prompt의 TTFT와 비슷하고, 뒤 조각일수록 간격이 길다.
    eps512, ttft512 = gpu_episodes(512)
    eps8192, ttft8192 = gpu_episodes(8192)
    sums = [round(sum(e)) for e in eps512]
    print(
        f"과제 4: budget 512의 긴 간격 {[len(e) for e in eps512]}개씩, 합 {sums} ms, "
        f"TTFT {[round(t) for t in ttft512[:2]]} ms / budget 8192는 {[round(e[0]) for e in eps8192]} ms"
    )
    assert [len(e) for e in eps512] == [15, 15] and [len(e) for e in eps8192] == [1, 1]
    assert sums == [279, 279] and all(0 < t - s < 25 for s, t in zip(sums, ttft512, strict=False))
    # 같은 511 token 조각인데 간격이 11.8 ms에서 25.9 ms로 는다. 뒤 조각이 앞 KV를 더 읽기 때문이다.
    first = eps512[0]
    assert round(first[0], 1) == 11.8 and round(max(first), 1) == 25.9
    reread = [w.reread_kv for w in attention_work([511] * prefill_steps(GPU_PROMPT, 512, 1))]
    assert prefill_steps(GPU_PROMPT, 512, 1) == 16 and reread[-1] == 511 * 15
    print("모두 맞다")


if __name__ == "__main__":
    main()
