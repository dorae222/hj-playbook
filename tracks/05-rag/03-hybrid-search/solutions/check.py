"""03-hybrid-search 과제의 답을 코드로 확인한다. lesson 폴더에서 `python -m solutions.check`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "shared"), str(HERE.parent / "01-bm25")]

import hybrid_toy as toy  # noqa: E402

# 과제 1: D2와 D3의 관련도를 서로 바꾼다.
SWAPPED_REL = {**toy.REL, "D2": toy.REL["D3"], "D3": toy.REL["D2"]}
# 과제 2: 쿼리 벡터의 넷째 값을 0.6 -> 0.1로 줄인다(글이 "D4의 내적이 0.75로 떨어진다"고 한 경우).
SMALL_Q = np.array([0.8, 0.2, 0.0, 0.1])


def check_swapped_relevance() -> None:
    """과제 1: RRF가 1.00, 가중 합이 0.89. 좋아 보이는 방식이 관련도에 따라 바뀐다."""
    expected = {"TF-IDF": 0.50, "BM25": 0.76, "Dense": 0.82, "RRF": 1.00, "가중 합": 0.89}
    for name, order in toy.orders().items():
        got = round(toy.ndcg(order, rel=SWAPPED_REL), 2)
        print(f"과제 1: {name:<6} {' '.join(order)}  nDCG@3 {got:.2f}")
        assert got == expected[name]


def check_small_query() -> None:
    """과제 2: D4 내적이 0.75로 D1과 같아져 Dense 1위가 D1, RRF는 D3이 2위로 올라 0.84."""
    dense = toy.dense_dot(SMALL_Q)
    print("과제 2: 내적", {d: round(v, 2) for d, v in dense.items()})
    assert round(dense["D4"], 2) == round(dense["D1"], 2) == 0.75
    expected = {"Dense": ("D1 D4 D2 D3 D5", 1.00), "RRF": ("D1 D3 D4 D2 D5", 0.84)}
    got = toy.orders(SMALL_Q)
    for name, (order, ndcg) in expected.items():
        print(f"과제 2: {name:<6} {' '.join(got[name])}  nDCG@3 {toy.ndcg(got[name]):.2f}")
        assert " ".join(got[name]) == order
        assert round(toy.ndcg(got[name]), 2) == ndcg


def check_truncation() -> None:
    """과제 3: 합친 목록 평균 171.4개, 정답 없는 질문 8개(전체) / 10개(앞 100개), BM25 놓침 32개 중 22개."""
    from hybrid import fuse_runs_rrf
    from hybrid_scifact import load_split, to_run
    from scifact import load_corpus

    docs = load_corpus()
    dev = load_split("dev", docs)
    runs = [to_run(s, docs, dev.queries) for s in (dev.bm25, dev.dense)]
    fused = fuse_runs_rrf(runs)  # 자르지 않는다

    def misses(n: int) -> set[str]:
        return {q for q, r in fused.items() if not set(r[:n]) & dev.qrels[q]}

    mean_len = sum(len(r) for r in fused.values()) / len(fused)
    bm25_miss = {q for q, r in runs[0].items() if not set(r) & dev.qrels[q]}
    saved = len(bm25_miss - misses(100))
    print(
        f"과제 3: 합친 길이 평균 {mean_len:.1f}, 정답 없음 전체 {len(misses(200))}, 앞 100개 "
        f"{len(misses(100))}, BM25가 놓친 {len(bm25_miss)}개 중 {saved}개를 살림"
    )
    assert round(mean_len, 1) == 171.4
    assert (len(misses(200)), len(misses(100)), len(bm25_miss), saved) == (8, 10, 32, 22)


if __name__ == "__main__":
    check_swapped_relevance()
    check_small_query()
    check_truncation()
    print("모든 답이 맞다")
