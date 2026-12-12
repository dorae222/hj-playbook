"""lesson 05 과제의 답을 코드로 확인한다. lesson 폴더에서 `uv run python -m solutions.check`."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np
from run import JSON_PROMPT, JSON_TARGET, P, Q
from spec_decode import (
    SpecStats,
    accept_rule,
    expected_tokens,
    prompt_lookup,
    stats_delta,
    stats_from_metrics,
)

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
# GPU 기록의 draft 길이(num_speculative_tokens). 글과 같은 3이다.
K = 3


def gpu_stats() -> dict[str, SpecStats]:
    """n-gram을 켠 서버의 카운터를 prompt 묶음별로 나눈다(free는 copy 뒤 값을 뺀다)."""
    copy = stats_from_metrics((LOG_DIR / "l05-ngram.after-copy.metrics.txt").read_text())
    both = stats_from_metrics((LOG_DIR / "l05-ngram.after-free.metrics.txt").read_text())
    return {"copy": copy, "free": stats_delta(both, copy)}


def tpot_median(cfg: str, name: str) -> float:
    """한 서버, 한 prompt 묶음(3번 반복)의 TPOT 중앙값(ms)."""
    rows = [json.loads(x) for x in (LOG_DIR / f"l05-{cfg}.jsonl").read_text().splitlines()]
    return statistics.median(r["tpot_ms"] for r in rows if r["name"] == name)


def lookup_summary(min_n: int, max_n: int, k: int) -> tuple[int, int, int]:
    """JSON 예제를 prompt lookup으로 따라갔을 때 (target 호출 수, 낸 draft, 받아들인 draft)."""
    calls = prompt_lookup(JSON_PROMPT, JSON_TARGET, min_n, max_n, k)
    return len(calls), sum(len(c.draft.tokens) for c in calls), sum(c.accepted for c in calls)


def main() -> None:
    """과제마다 답을 계산해 출력하고, answers.md의 값과 같은지 assert로 확인한다."""
    # 과제 1: draft가 다섯 token을 똑같이 0.2씩 내면.
    uniform = accept_rule(P, np.full(5, 0.2))
    print(f"과제 1: 균등 draft α {uniform.alpha:.2f}, p' {np.round(uniform.residual, 2).tolist()}")
    assert round(uniform.alpha, 2) == 0.75 and round(accept_rule(P, Q).alpha, 2) == 0.70
    assert np.round(uniform.accept, 2).tolist() == [1.0, 1.0, 1.0, 0.5, 0.25]
    assert np.round(uniform.residual, 2).tolist() == [0.8, 0.2, 0.0, 0.0, 0.0]

    # 과제 2: GPU 카운터의 acceptance rate를 독립 가정의 식에 넣으면.
    stats = gpu_stats()
    for name, iid, real in (("copy", 2.73, 3.24), ("free", 1.36, 1.80)):
        s = stats[name]
        pred = expected_tokens(s.acceptance_rate, K)
        print(f"과제 2: {name} 식 {pred:.2f}, 실제 {s.mean_acceptance_length:.2f}")
        assert (round(pred, 2), round(s.mean_acceptance_length, 2)) == (iid, real)
    copy = stats["copy"]
    # 앞 위치가 맞았을 때 다음 위치가 맞을 비율. 독립이면 첫 위치(0.79)와 같아야 한다.
    cond = [b / a for a, b in zip(copy.per_position, copy.per_position[1:], strict=False)]
    first = copy.per_position[0] / copy.num_drafts
    assert round(first, 2) == 0.79 and [round(c, 2) for c in cond] == [0.94, 0.95]

    # 과제 3: n-gram 길이와 draft 길이를 바꾸면.
    print(f"과제 3: n 1~2 K 3 {lookup_summary(1, 2, 3)}, n 2~4 K 3 {lookup_summary(2, 4, 3)}")
    assert lookup_summary(1, 2, 3) == (5, 9, 5)
    assert lookup_summary(2, 4, 3) == (6, 6, 4)
    assert lookup_summary(1, 2, 5) == (4, 10, 6)

    # 과제 4: TPOT로 본 속도와 mean acceptance length.
    for name, speed, step in (("copy", 2.92, 1.11), ("free", 1.76, 1.02)):
        base, ngram = tpot_median("base", name), tpot_median("ngram", name)
        # 확인 한 번의 시간 = token 하나의 시간 × 확인 한 번에 나오는 token 수.
        verify = ngram * stats[name].mean_acceptance_length
        print(
            f"과제 4: {name} {base / ngram:.2f}배, 확인 {verify:.2f} ms = base의 {verify / base:.2f}배"
        )
        assert (round(base / ngram, 2), round(verify / base, 2)) == (speed, step)
    print("모두 맞다")


if __name__ == "__main__":
    main()
