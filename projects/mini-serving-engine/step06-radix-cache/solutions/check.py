"""step06 과제의 답을 코드로 확인한다. 이 단계 폴더에서 `uv run python -m solutions.check`."""

from __future__ import annotations

from mini_engine.radix_scenarios import (
    make_radix_core,
    order_traces,
    radix_manager,
    radix_prompts,
    radix_shared_prefix_hit,
    serve,
    span,
)

# 과제 2: 자리 32 token을 page 4로 나눈다(page 8개).
PAGE4_SLOTS = 32
PAGE4_SIZE = 4
# 과제 3에서 훑을 page 크기, 공통 prefix 길이, 질문 길이.
PAGE_SIZES = (1, 4, 16, 64)
PREFIX_LENS = range(1, 100)
QUESTION_LENS = range(0, 13)


def check_orders() -> None:
    """과제 1: 세 차례의 요청별 hit과 지운 leaf."""
    expected = {
        "ABEC": ({"A": 0, "B": 8, "E": 8, "C": 0}, {"C": ["A1 A2", "B1~B6", "E1 E2 E3"]}),
        "ACE": ({"A": 0, "C": 0, "E": 0}, {"C": ["S1~A2"], "E": ["C1~C22"]}),
        "CAB": ({"C": 0, "A": 0, "B": 8}, {"A": ["C1~C22"]}),
    }
    for order, (hits, evicted) in expected.items():
        traces = order_traces(order)
        got_hits = {t.name: t.hit for t in traces}
        got_evicted = {t.name: [span(e.key) for e in t.evicted] for t in traces if t.evicted}
        print(f"과제 1: {', '.join(order)} → hit {got_hits}, 지움 {got_evicted}")
        assert (got_hits, got_evicted) == (hits, evicted)


def check_page4() -> None:
    """과제 2: page 4에서 A, B, E의 상한, hit, 끝난 뒤의 tree."""
    core = make_radix_core(PAGE4_SLOTS, page_size=PAGE4_SIZE)
    prompts = radix_prompts()
    rows = [serve(core, name, prompts[name]) for name in "ABE"]
    got = [(t.name, t.bound, t.bound // PAGE4_SIZE * PAGE4_SIZE, t.hit) for t in rows]
    print(f"과제 2: (요청, 상한, page로 내린 길이, hit) {got}")
    assert got == [("A", 9, 8, 0), ("B", 13, 12, 8), ("E", 10, 8, 8)]
    lines = radix_manager(core).tree.lines(span)
    print("과제 2: tree", lines)
    assert lines == ["[S1~S8] 8 token", "  [B1~B4] 4 token, leaf"]


def expected_hit(prefix: int, question: int, page: int) -> int:
    """과제 3의 식: 공통 prefix와 상한(token 수 - 1) 가운데 짧은 쪽을 page 배수로 내린다."""
    return min(prefix, prefix + question - 1) // page * page


def check_formula() -> None:
    """과제 3: 식과 실제 RadixKVCacheManager의 hit이 모든 조합에서 같은지."""
    count = 0
    for page in PAGE_SIZES:
        for prefix in PREFIX_LENS:
            for question in QUESTION_LENS:
                got = radix_shared_prefix_hit(prefix, question, page)
                assert got == expected_hit(prefix, question, page), (page, prefix, question)
                count += 1
    print(f"과제 3: {count}개 조합에서 식이 맞다")
    page_hits = [expected_hit(341, 20, g) for g in (1, 16, 64)]
    print(f"과제 3: prefix 341 질문 20 → page 1, 16, 64에서 {page_hits}")
    assert page_hits == [341, 336, 320]


def main() -> None:
    """세 과제의 답을 차례로 확인한다."""
    check_orders()
    check_page4()
    check_formula()
    print("모두 맞다")


if __name__ == "__main__":
    main()
