"""SciFact chunking 결과(results/chunk_scifact.csv)의 숫자와 불변식을 지킨다.

CSV는 `python run.py scifact`가 쓴다. 없으면 건너뛴다. 결과 읽기와 README의 표가 이 숫자를 쓴다.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

CSV = Path(__file__).resolve().parents[1] / "results" / "chunk_scifact.csv"
pytestmark = pytest.mark.skipif(not CSV.exists(), reason="python run.py scifact를 먼저 돌린다")


@pytest.fixture(scope="module")
def table() -> dict[tuple[str, str, str, str], dict]:
    with CSV.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {(r["chunking"], r["title"], r["retriever"], r["select"]): r for r in rows}


def hit(table, chunking, retriever, select, title="False") -> float:
    return float(table[(chunking, title, retriever, select)]["evidence_hit"])


def test_rows_and_index_sizes(table) -> None:
    # 9가지 자르기 x 검색기 2 x 고르기 4 = 72행. 문장 45,952개, 두 문장 24,301, 세 문장 17,031, 겹침 40,769, 초록 5,183
    assert len(table) == 72
    sizes = {r["chunking"]: int(r["index_chunks"]) for r in table.values()}
    assert sizes == {
        "sent1": 45_952,
        "sent2": 24_301,
        "sent3": 17_031,
        "sent2-overlap1": 40_769,
        "doc": 5_183,
    }


def test_budget_is_never_exceeded(table) -> None:
    # 불변식: 글자 예산으로 고른 행의 평균 글자 수는 예산을 넘지 않는다
    for (_, _, _, select), r in table.items():
        if select.endswith("chars"):
            assert float(r["chars"]) <= int(select.split()[0])


def test_top5_favors_big_chunks_but_pastes_more(table) -> None:
    # README 표: top-5로 고르면 초록 통째가 0.9096으로 가장 높지만 8,246자를 붙인다(한 문장은 0.75, 935자)
    doc = table[("doc", "True", "bge-small cosine", "top5")]
    one = table[("sent1", "False", "bge-small cosine", "top5")]
    assert round(float(doc["evidence_hit"]), 4) == 0.9096
    assert round(float(doc["chars"])) == 8246
    assert round(float(one["evidence_hit"]), 4) == 0.75
    assert round(float(one["chars"])) == 935


def test_same_budget_dense(table) -> None:
    # README 표(bge-small, 1,500자): 한 문장 0.7713, 두 문장 0.7553, 세 문장 0.7234, 겹침 0.7394, 초록 0.6117
    got = [
        hit(table, c, "bge-small cosine", "1500 chars")
        for c in ("sent1", "sent2", "sent3", "sent2-overlap1")
    ]
    assert [round(x, 4) for x in got] == [0.7713, 0.7553, 0.7234, 0.7394]
    assert round(hit(table, "doc", "bge-small cosine", "1500 chars", "True"), 4) == 0.6117


def test_same_budget_bm25(table) -> None:
    # README 표(BM25, 1,500자): 한 문장 0.6064, 두 문장 0.6223, 세 문장 0.6383, 초록 0.5585
    got = [hit(table, c, "BM25", "1500 chars") for c in ("sent1", "sent2", "sent3")]
    assert [round(x, 4) for x in got] == [0.6064, 0.6223, 0.6383]
    assert round(hit(table, "doc", "BM25", "1500 chars", "True"), 4) == 0.5585
    # 같은 예산에서는 초록 통째가 두 검색기 모두 가장 낮다
    for retriever in ("BM25", "bge-small cosine"):
        doc = hit(table, "doc", retriever, "1500 chars", "True")
        assert all(
            hit(table, c, retriever, "1500 chars") > doc for c in ("sent1", "sent2", "sent3")
        )


def test_title_helps_bm25_sentences(table) -> None:
    # README: 한 문장 chunk 앞에 제목을 붙이면 BM25 1,500자에서 0.6064 -> 0.6596, 750자에서는 0.5319 -> 0.5106
    assert round(hit(table, "sent1", "BM25", "1500 chars", "True"), 4) == 0.6596
    assert round(hit(table, "sent1", "BM25", "750 chars"), 4) == 0.5319
    assert round(hit(table, "sent1", "BM25", "750 chars", "True"), 4) == 0.5106
    # bge-small 3,000자: 0.8032 -> 0.8564
    assert round(hit(table, "sent1", "bge-small cosine", "3000 chars"), 4) == 0.8032
    assert round(hit(table, "sent1", "bge-small cosine", "3000 chars", "True"), 4) == 0.8564
