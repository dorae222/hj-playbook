"""step02 과제의 답을 코드로 확인한다. 이 단계 폴더에서 `uv run python -m solutions.check`."""

from __future__ import annotations

import math

from mini_engine.scenarios import long_prompt_chunks, make_example_core, run_steps

# 과제 1에서 훑을 threshold 범위. C의 prompt 길이(10)까지 보면 충분하다.
THRESHOLDS = range(1, 11)
# 예제를 끝까지 보기에 넉넉한 step 수. threshold 1이면 C가 step 10에 첫 token을 낸다.
NUM_STEPS = 12


def first_token_steps(threshold: int) -> dict[str, int]:
    """threshold를 준 예제에서 C, D의 첫 token step."""
    records = run_steps(make_example_core(threshold=threshold), NUM_STEPS)
    return {n: next(r.step for r in records if r.new_token_ids.get(n)) for n in "CD"}


def min_decoding_for_extra_step(budget: int, prompt_len: int, base_steps: int) -> int:
    """prefill이 base_steps보다 한 step 더 걸리기 시작하는 decode 요청 수(과제 3의 식)."""
    # base_steps × (budget - k) < prompt_len 을 만족하는 가장 작은 k.
    return budget - math.ceil(prompt_len / base_steps) + 1


def main() -> None:
    """과제 1~3의 답을 찍고 assert로 확인한다."""
    table = {t: first_token_steps(t) for t in THRESHOLDS}
    for t, f in table.items():
        print(f"과제 1: threshold {t:2d} → C {f['C']:2d}, D {f['D']}")
    d_first = [t for t, f in table.items() if f["D"] < f["C"]]
    assert max(d_first) == 4
    assert min(table, key=lambda t: table[t]["D"]) == 3

    plans = {
        b: run_steps(make_example_core(b, False), 1)[0].num_scheduled_tokens for b in (11, 12, 15)
    }
    print("과제 2:", plans)
    assert "C" not in plans[11] and "C" in plans[12] and "D" in plans[15]

    k = min_decoding_for_extra_step(2048, 16384, 9)
    print("과제 3: 식", k, "→", len(long_prompt_chunks(2048, k)), "step")
    assert k == 228
    assert len(long_prompt_chunks(2048, k - 1)) == 9 and len(long_prompt_chunks(2048, k)) == 10


if __name__ == "__main__":
    main()
