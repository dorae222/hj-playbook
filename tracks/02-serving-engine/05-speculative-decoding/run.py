"""수락 규칙, γ 표, prompt lookup 예제, vLLM 지표 계산을 차례로 출력한다.

uv run python run.py                       # 글의 값: α 0.8, c 0.1, K 3, n-gram 1~2
uv run python run.py --alpha 0.6 --c 0.3
uv run python run.py --k 2 --max-n 1 --leftmost
"""

from __future__ import annotations

import argparse

import numpy as np
from spec_decode import (
    accept_rule,
    best_gamma,
    expected_tokens,
    prompt_lookup,
    speedup,
    stats_from_histogram,
)

TOKENS = ["맑다", "흐리다", "춥다", "덥다", "좋다"]
Q = np.array([0.20, 0.45, 0.10, 0.20, 0.05])  # draft model, 「Speculative Decoding」 글의 분포
P = np.array([0.40, 0.25, 0.20, 0.10, 0.05])  # target model
JSON_PROMPT = [
    "{",
    '"name"',
    ":",
    '"kim"',
    ",",
    '"city"',
    ":",
    '"seoul"',
    "}",
    "name을",
    "lee로",
    "바꿔",
]
JSON_TARGET = ["{", '"name"', ":", '"lee"', ",", '"city"', ":", '"seoul"', "}", "<eos>"]


def show_rule() -> None:
    """5 token 분포의 수락 확률과 거절 뒤 분포."""
    rule = accept_rule(P, Q)
    print("token   q     p     수락확률  p'")
    for t, q, p, a, r in zip(TOKENS, Q, P, rule.accept, rule.residual, strict=True):
        print(f"{t:<6} {q:.2f}  {p:.2f}  {a:.3f}    {r:.3f}")
    print(f"α = {rule.alpha:.2f}\n")


def show_gamma(alpha: float, c: float) -> None:
    """γ별 기대 token, step 비용, Speedup."""
    print(f"α = {alpha}, c = {c}")
    print("    γ  기대 token  step 비용  Speedup")
    for g in (1, 2, 4, 6, 8, 12, 16):
        print(
            f"{g:>5}  {expected_tokens(alpha, g):>9.2f}  {g * c + 1:>8.1f}  {speedup(alpha, g, c):>7.2f}"
        )
    g = best_gamma(alpha, c)
    print(
        f"Speedup이 가장 큰 γ = {g} ({speedup(alpha, g, c):.2f}배), 상한 1/(1 - α) = {1 / (1 - alpha):.2f}\n"
    )


def show_lookup(min_n: int, max_n: int, k: int, rightmost: bool) -> None:
    """JSON 예제를 prompt lookup으로 따라간다."""
    calls = prompt_lookup(JSON_PROMPT, JSON_TARGET, min_n, max_n, k, rightmost)
    print("호출  n  초안                          수락  확정된 token")
    for i, c in enumerate(calls, 1):
        draft = " ".join(c.draft.tokens) or "(없음)"
        print(
            f"{i:>4}  {c.draft.n}  {draft:<28} {c.accepted}/{len(c.draft.tokens)}  {' '.join(c.emitted)}"
        )
    drafted = sum(len(c.draft.tokens) for c in calls)
    accepted = sum(c.accepted for c in calls)
    rate = f"{100 * accepted / drafted:.1f}%" if drafted else "-"
    print(
        f"target 호출 {len(calls)}번으로 token {len(JSON_TARGET)}개, 초안 {drafted}개 중 {accepted}개 수락({rate})\n"
    )


def show_metrics() -> None:
    """vLLM 글의 두 요청을 카운터로 계산한다."""
    for name, hist in (("copy", [0, 0, 0, 12]), ("free", [34, 1, 0, 3])):
        s = stats_from_histogram(hist, k=3)
        print(
            f"{name}: 확인 {s.num_drafts}, draft {s.num_draft_tokens}, 받아들인 {s.num_accepted_tokens}, "
            f"위치별 {s.per_position}, acceptance rate {s.acceptance_rate:.3f}, "
            f"mean acceptance length {s.mean_acceptance_length:.2f}, target forward {s.target_forwards()}"
        )


def main(argv: list[str] | None = None) -> None:
    """손잡이를 읽어 네 부분을 출력한다."""
    p = argparse.ArgumentParser(description="speculative decoding 모형")
    p.add_argument("--alpha", type=float, default=0.8, help="draft 하나가 수락될 확률")
    p.add_argument("--c", type=float, default=0.1, help="draft 한 번 / target 한 번의 시간 비")
    p.add_argument("--min-n", type=int, default=1, help="prompt_lookup_min")
    p.add_argument("--max-n", type=int, default=2, help="prompt_lookup_max")
    p.add_argument("--k", type=int, default=3, help="num_speculative_tokens")
    p.add_argument(
        "--leftmost", action="store_true", help="여러 곳이 맞으면 가장 왼쪽(Transformers)"
    )
    args = p.parse_args(argv)
    show_rule()
    show_gamma(args.alpha, args.c)
    show_lookup(args.min_n, args.max_n, args.k, not args.leftmost)
    show_metrics()


if __name__ == "__main__":
    main()
