"""짝 글 「Hybrid Search를 문서 5개로 계산해 보기: BM25, Dense, RRF, Reranking」의 예제 숫자를 지킨다.

숫자가 글과 다르면 글이 기준이다. 각 assert 위 주석에 글의 어느 출력인지 적었다.
"""

from __future__ import annotations

import hybrid_toy as toy
import pytest
from hybrid import crossover_alpha, order_by, rrf_contribution, rrf_scores


def _round(scores: dict[str, float], nd: int) -> list[float]:
    return [round(scores[d], nd) for d in toy.DOCS]


def test_sparse_scores() -> None:
    index = toy.toy_index()
    # 글 "Sparse 점수" 출력: avgdl = 5.2, idf(BM25) [0.539, 0.288, 0.875]
    assert index.avgdl == pytest.approx(5.2)
    assert [round(index.idf(w), 3) for w in toy.QUERY] == [0.539, 0.288, 0.875]
    # 같은 출력의 TF-IDF 열 1.65 / 2.20 / 1.14 / 0.51 / 0.22
    assert _round(toy.tfidf(), 2) == [1.65, 2.20, 1.14, 0.51, 0.22]
    # BM25 열 2.06 / 1.01 / 1.28 / 0.60 / 0.35
    assert _round(toy.bm25(), 2) == [2.06, 1.01, 1.28, 0.60, 0.35]
    # "b = 0 (길이 보정을 끔)" 줄: D1 1.7, D2 1.3, D3 1.16, D4 0.54, D5 0.29
    assert _round(toy.bm25(b=0), 2) == [1.70, 1.30, 1.16, 0.54, 0.29]


def test_dense_scores_and_ranks() -> None:
    # 글 "Dense 점수" 출력: 내적 0.80 / 0.62 / 0.56 / 1.00 / 0.30, 코사인 0.818 / 0.641 / 0.596 / 0.986 / 0.302
    assert _round(toy.dense_dot(), 2) == [0.80, 0.62, 0.56, 1.00, 0.30]
    assert _round(toy.dense_cosine(), 3) == [0.818, 0.641, 0.596, 0.986, 0.302]
    # 같은 출력의 순위 열: D4는 Dense 1위, BM25 4위
    assert toy.ranks(toy.dense_dot())["D4"] == 1
    assert toy.ranks(toy.bm25())["D4"] == 4


def test_rrf_table() -> None:
    rb, rd = toy.ranks(toy.bm25()), toy.ranks(toy.dense_dot())
    fused = rrf_scores([rb, rd])
    # 글 "RRF" 출력의 RRF 점수 열 0.0325 / 0.0317 / 0.0318 / 0.0320 / 0.0308
    assert _round(fused, 4) == [0.0325, 0.0317, 0.0318, 0.0320, 0.0308]
    # 같은 출력의 "k = 1" 줄 0.83 / 0.5 / 0.53 / 0.7 / 0.33, 비율 1.016 / 1.190
    fused1 = rrf_scores([rb, rd], k=1)
    assert _round(fused1, 2) == [0.83, 0.50, 0.53, 0.70, 0.33]
    assert round(fused["D1"] / fused["D4"], 3) == 1.016
    assert round(fused1["D1"] / fused1["D4"], 3) == 1.190
    # 그림 3: 5위의 값이 1위의 94%(k = 60), 33%(k = 1)
    assert round(rrf_contribution(5) / rrf_contribution(1), 2) == 0.94
    assert round(rrf_contribution(5, 1) / rrf_contribution(1, 1), 2) == 0.33


def test_weighted_sum_and_crossover() -> None:
    n1, n0 = toy.weighted(1.0), toy.weighted(0.0)
    # 글 "가중 합" 출력: BM25(0~1) 1.000 / 0.390 / 0.548 / 0.145 / 0.000, Dense(0~1) 0.714 / 0.457 / ...
    assert _round(n0, 3) == [1.000, 0.390, 0.548, 0.145, 0.000]
    assert _round(n1, 3) == [0.714, 0.457, 0.371, 1.000, 0.000]
    # alpha = 0.7로 섞은 점수 0.800 / 0.437 / 0.424 / 0.743 / 0.000
    assert _round(toy.weighted(0.7), 3) == [0.800, 0.437, 0.424, 0.743, 0.000]
    # alpha 0.75 줄: D4 0.7861이 D1 0.7857을 겨우 앞선다
    s = toy.weighted(0.75)
    assert (round(s["D1"], 4), round(s["D4"], 4)) == (0.7857, 0.7861)
    assert order_by(s)[0] == "D4" and order_by(toy.weighted(0.5))[0] == "D1"
    # "D1과 D4가 뒤집히는 alpha = 0.7496", 그림 5의 D2·D3 교차점 0.648
    assert round(crossover_alpha(n1["D1"], n0["D1"], n1["D4"], n0["D4"]), 4) == 0.7496
    assert round(crossover_alpha(n1["D2"], n0["D2"], n1["D3"], n0["D3"]), 3) == 0.648


ORDERS = {
    "TF-IDF": ("D2 D1 D3 D4 D5", 0.61, 0.67),
    "BM25": ("D1 D3 D2 D4 D5", 0.74, 0.67),
    "Dense": ("D4 D1 D2 D3 D5", 0.92, 1.00),
    "RRF": ("D1 D4 D3 D2 D5", 0.89, 0.67),
    "가중 합": ("D1 D4 D2 D3 D5", 1.00, 1.00),
}


@pytest.mark.parametrize("method", list(ORDERS))
def test_ndcg_table(method: str) -> None:
    # 글 "nDCG@3" 출력의 한 줄: 순서, nDCG@3, Recall@3
    order, ndcg, recall = ORDERS[method]
    got = toy.orders()[method]
    assert " ".join(got) == order
    assert round(toy.ndcg(got), 2) == ndcg
    assert round(toy.recall(got), 2) == recall


def test_idcg() -> None:
    # 글 "nDCG@3" 출력 첫 줄: IDCG@3 = 4.7619 (이상적인 순서 D1 D4 D2)
    from eval_metrics import dcg

    assert round(dcg([3, 2, 1]), 4) == 4.7619


RERANK = {"TF-IDF": (0.76, 1.00), "BM25": (0.76, 1.00), "Dense": (1.00, 1.00), "RRF": (0.89, 1.00)}


@pytest.mark.parametrize("method", list(RERANK))
def test_rerank_oracle(method: str) -> None:
    # 글 "Reranking" 흉내 출력: 후(3개), 후(4개) 열. RRF는 후보 3개로는 0.89 그대로다.
    after3, after4 = RERANK[method]
    order = toy.orders()[method]
    assert round(toy.ndcg(toy.rerank_oracle(order, 3)), 2) == after3
    assert round(toy.ndcg(toy.rerank_oracle(order, 4)), 2) == after4


def test_rerank_with_model_scores() -> None:
    # 글 "실제 cross-encoder" 출력: 모델 점수로 RRF 상위 4개를 다시 놓으면 D1 D2 D4 D3 D5, nDCG@3 0.97
    model = {"D1": 1.000, "D2": 0.813, "D3": 0.626, "D4": 0.757, "D5": 0.179}
    rrf_order = toy.orders()["RRF"]
    assert toy.rerank_with(rrf_order, 3, model.get) == rrf_order
    four = toy.rerank_with(rrf_order, 4, model.get)
    assert " ".join(four) == "D1 D2 D4 D3 D5"
    assert round(toy.ndcg(four), 2) == 0.97
