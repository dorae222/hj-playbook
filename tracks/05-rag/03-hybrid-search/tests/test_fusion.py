"""합치는 함수의 불변식과, README·노트북에 적은 SciFact 결과(results/*.csv)를 지킨다."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from hybrid import fuse_runs_rrf, minmax, rrf_scores
from hybrid_scifact import top_minmax

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_rrf_skips_missing_list() -> None:
    # 한 목록에만 있는 문서는 그 목록의 항만 받는다(Elasticsearch와 같은 규칙)
    fused = rrf_scores([{"a": 1, "b": 2}, {"a": 1}], k=60)
    assert fused["a"] == pytest.approx(2 / 61)
    assert fused["b"] == pytest.approx(1 / 62)


def test_fuse_runs_keeps_depth_and_order() -> None:
    runs = [{"q": ["a", "b", "c"]}, {"q": ["c", "a", "d"]}]
    fused = fuse_runs_rrf(runs, k=60, depth=2)
    # a: 1/61 + 1/62, c: 1/63 + 1/61 -> a가 앞
    assert fused == {"q": ["a", "c"]}


def test_minmax_range_per_row() -> None:
    x = np.random.default_rng(0).normal(size=(4, 9))
    m = minmax(x, axis=1)
    assert m.min(axis=1) == pytest.approx(np.zeros(4))
    assert m.max(axis=1) == pytest.approx(np.ones(4))
    assert np.array_equal(m.argmax(axis=1), x.argmax(axis=1))


def test_top_minmax_zeroes_outside_top() -> None:
    x = np.array([[5.0, 1.0, 3.0, 4.0, 2.0]])
    out = top_minmax(x, depth=3)
    # 상위 3개(5, 4, 3)가 1, 0.5, 0, 나머지는 0
    assert out.tolist() == [[1.0, 0.0, 0.0, 0.5, 0.0]]


def _rows(name: str) -> dict[str, dict[str, str]]:
    path = RESULTS / name
    if not path.exists():
        pytest.skip("python run.py scifact를 먼저 돌린다")
    return {r["method"]: r for r in csv.DictReader(path.open())}


def test_scifact_summary() -> None:
    rows = _rows("hybrid_scifact.csv")
    # README "예상 결과": BM25 0.6605와 bge-small 0.7127은 01, 02 lesson의 값 그대로다
    assert rows["BM25"]["ndcg@10"] == "0.6605"
    assert rows["bge-small cosine"]["ndcg@10"] == "0.7127"
    # RRF k=60은 nDCG@10 0.7082로 bge-small 하나보다 낮고, recall@100은 0.9417 -> 0.965로 오른다
    rrf = rows["RRF k=60"]
    assert (rrf["ndcg@10"], rrf["recall@100"]) == ("0.7082", "0.965")
    # train에서 고른 상위 안 min-max(alpha 0.7)가 dev 0.7305로 여섯 줄 가운데 가장 높다
    best = max(rows.values(), key=lambda r: float(r["ndcg@10"]))
    assert best["method"] == "min-max top alpha=0.7 (train)"
    assert best["ndcg@10"] == "0.7305"


def test_scifact_ceiling() -> None:
    path = RESULTS / "hybrid_ceiling.csv"
    if not path.exists():
        pytest.skip("python run.py scifact를 먼저 돌린다")
    rows = list(csv.DictReader(path.open()))
    get = {(r["method"], r["candidates"]): float(r["oracle_ndcg@10"]) for r in rows}
    # README "예상 결과": 후보 100개를 완벽하게 다시 놓아도 BM25는 0.8878, RRF k=60은 0.9654가 상한
    assert get[("BM25", "100")] == 0.8878
    assert get[("RRF k=60", "100")] == 0.9654
    # 후보 수를 늘리면 상한은 줄지 않는다
    for method in {r["method"] for r in rows}:
        values = [get[(method, n)] for n in ("10", "20", "50", "100")]
        assert values == sorted(values)
