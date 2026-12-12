"""글의 요청 A~D를 token budget 여럿으로 돌려 step 표, budget sweep, Attention의 일을 출력한다.

uv run python run.py                       # budget 24와 8, 글의 표
uv run python run.py --budgets 24 8 --no-chunk     # 끄면 budget 8에는 C(prompt 20)가 들어가지 못한다
uv run python run.py --budgets 10 --sweep 9 10 11
"""

from __future__ import annotations

import argparse

from chunked_prefill import POST_REQS, Run, attention_work, max_itl_ms, prefill_steps, simulate


def show(run: Run) -> None:
    """step 표와 요청별 (첫 token, 끝) 한 줄."""
    print(f"[max_num_batched_tokens={run.budget}]")
    print("step  scheduled          total  sampled  finished  waiting")
    for s in run.steps:
        sched = " ".join(f"{k}:{v}" for k, v in s.scheduled.items())
        print(
            f"{s.step:>4}  {sched:<18} {s.total:>5}  {' '.join(s.sampled) or '-':<8} "
            f"{' '.join(s.finished) or '-':<9} {' '.join(s.waiting) or '-'}"
        )
    pairs = ", ".join(f"{n} ({run.first_token[n]}, {run.finish[n]})" for n in sorted(run.finish))
    print(f"(첫 token, 끝) {pairs}")
    print(
        f"전체 {len(run.steps)} step, 합 {run.total_tokens()}, 최대 {run.max_step_tokens()}, "
        f"C 첫 token까지 {run.tokens_until_first('C')} token\n"
    )


def sweep(budgets: list[int]) -> None:
    """budget을 바꿔 C의 조각과 첫 token을 본다. step 수는 ceil(L/(B-n))과 같아야 한다."""
    print("budget  C의 chunk      step 수  ceil(L/(B-n))  C 첫 token  D 첫 token  최대")
    for b in budgets:
        r = simulate(POST_REQS, b)
        ch = " ".join(map(str, r.chunks("C")))
        print(
            f"{b:<7} {ch:<14} {len(r.chunks('C')):<8} {prefill_steps(20, b, 2):<14} "
            f"{r.first_token['C']:<11} {r.first_token['D']:<11} {r.max_step_tokens()}"
        )


def main(argv: list[str] | None = None) -> None:
    """손잡이를 읽어 표를 출력한다."""
    p = argparse.ArgumentParser(description="chunked prefill 모형")
    p.add_argument("--budgets", type=int, nargs="+", default=[24, 8], help="max_num_batched_tokens")
    p.add_argument("--no-chunk", action="store_true", help="chunked prefill을 끈다")
    p.add_argument("--sweep", type=int, nargs="+", default=[6, 8, 12, 16, 22, 24])
    p.add_argument("--chunk", type=int, default=512, help="가장 긴 ITL 모형의 조각 크기")
    args = p.parse_args(argv)
    for b in args.budgets:
        try:
            show(simulate(POST_REQS, b, chunked=not args.no_chunk))
        except ValueError as e:
            # chunked prefill을 끄고 budget이 가장 긴 prompt보다 작으면 표를 만들 수 없다.
            print(f"[max_num_batched_tokens={b}] {e}\n")
    sweep(args.sweep)
    print("\nchunk     Query-Key 쌍         다시 읽는 KV")
    for chunks in ([20], [10, 10], [6, 6, 6, 2]):
        w = attention_work(chunks)
        print(
            f"{' '.join(map(str, chunks)):<9} {str([x.qk_pairs for x in w]):<20} {[x.reread_kv for x in w]}"
        )
    print(f"\nprompt  가장 긴 ITL(ms) 통째로  chunk {args.chunk}")
    for prompt in (200, 1000, 4000, 10000):
        print(f"{prompt:>6}  {max_itl_ms(prompt):>20.1f}  {max_itl_ms(prompt, args.chunk):>9.1f}")


if __name__ == "__main__":
    main()
