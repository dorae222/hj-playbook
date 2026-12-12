"""SciFact에서 RAPTOR 층을 더한 실험. 함수 단위 확인과 results/raptor_scifact*.csv의 숫자.

CSV가 없으면 숫자 테스트는 건너뛴다(run.py scifact가 만든다).
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import raptor_scifact as rs
from scifact import Doc

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_n_clusters() -> None:
    # README: 묶음 수는 ceil(문장 수 / 3), 서로 다른 벡터 수보다 많게 두지 않는다
    rng = np.random.default_rng(0)
    assert rs.n_clusters(rng.normal(size=(9, 4))) == 3
    assert rs.n_clusters(rng.normal(size=(1, 4))) == 1
    same = np.repeat(rng.normal(size=(2, 4)), 5, axis=0)  # 서로 다른 문장 2개가 다섯 번씩
    assert rs.n_clusters(same) == 2


def test_doc_nodes_keep_sentence_order() -> None:
    # Chunk 불변식: sent_ids는 오름차순이고 글은 그 순서로 이어 붙인다. 묶음 노드 벡터는 길이 1
    x = np.array([[1, 0], [0, 1], [1, 0.1], [0.1, 1], [1, 0], [0, 1]], dtype=float)
    doc = Doc("d", "title", tuple(f"s{i}" for i in range(6)))
    chunks, vecs = rs.doc_nodes(doc, x)
    assert sorted(i for c in chunks for i in c.sent_ids) == list(range(6))
    for c in chunks:
        assert list(c.sent_ids) == sorted(c.sent_ids)
        assert c.text == " ".join(f"s{i}" for i in c.sent_ids)
    assert np.allclose([np.linalg.norm(v) for v in vecs], 1)
    assert chunks[0].sent_ids[0] == 0  # 첫 문장이 든 묶음이 맨 앞


def read(name: str) -> list[dict]:
    path = RESULTS / name
    if not path.exists():
        pytest.skip(f"{name}이 없다. run.py scifact를 먼저 돌린다")
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def hit(rows: list[dict], index: str, budget: int) -> float:
    r = next(r for r in rows if r["index"] == index and int(r["budget"]) == budget)
    return round(float(r["evidence_hit"]), 4)


def test_sentences_only_matches_05() -> None:
    # README: 문장만 쓴 index는 05-chunking의 sent1과 같다. 1,500자에서 0.7713
    rows = read("raptor_scifact.csv")
    assert [hit(rows, "sentences only", b) for b in rs.BUDGETS] == [0.6755, 0.7713, 0.8032]


def test_clusters_cost_budget() -> None:
    # README 표: 1,500자에서 묶음만 0.6543, 문장+묶음 0.7394, 문장+묶음+문서 0.7234. 모두 문장만보다 낮다
    rows = read("raptor_scifact.csv")
    got = [hit(rows, ix, 1_500) for ix in rs.INDEXES]
    assert got == [0.7713, 0.6543, 0.7394, 0.7234]


def test_doc_layer_helps_only_at_3000() -> None:
    # README: 3,000자에서는 문장+묶음+문서가 0.8085로 문장만(0.8032)보다 조금 높다
    rows = read("raptor_scifact.csv")
    assert hit(rows, "sentences+clusters+docs", 3_000) == 0.8085


def test_upper_share() -> None:
    # README: 1,500자에서 붙은 노드 가운데 위층 노드 비율 문장+묶음 0.564, 문장+묶음+문서 0.679
    rows = read("raptor_scifact.csv")
    share = {
        r["index"]: round(float(r["upper_share"]), 3) for r in rows if int(r["budget"]) == 1_500
    }
    assert (share["sentences+clusters"], share["sentences+clusters+docs"]) == (0.564, 0.679)


def test_multi_sentence_subset() -> None:
    # README: 여러 문장 근거가 있는 claim 24개에서도 문장만 0.5833이 가장 높고 문장+묶음은 0.5417
    rows = [
        r for r in read("raptor_scifact_subset.csv") if r["subset"] == "multi-sentence evidence"
    ]
    got = {r["index"]: round(float(r["evidence_hit"]), 4) for r in rows}
    assert int(rows[0]["claims"]) == 24
    assert got == {
        "sentences only": 0.5833,
        "clusters only": 0.4583,
        "sentences+clusters": 0.5417,
        "sentences+clusters+docs": 0.5417,
    }
