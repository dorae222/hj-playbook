"""SciFact에서 다시 매긴 결과(results/*.csv)가 README·노트북의 숫자와 같은지 지킨다. CSV가 없으면 건너뛴다."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
from rerank_scifact import pairs_to_score

RESULTS = Path(__file__).resolve().parents[1] / "results"
HYBRID = "min-max top alpha=0.7"


def read(name: str) -> list[dict]:
    path = RESULTS / name
    if not path.exists():
        pytest.skip(f"{name}가 없다. python run.py scifact를 먼저 돌린다")
    with path.open() as f:
        return list(csv.DictReader(f))


def cell(rows: list[dict], base: str, n: int, col: str = "ndcg@10") -> float:
    (row,) = [r for r in rows if r["base"] == base and int(r["candidates"]) == n]
    return float(row[col])


def test_pairs_to_score_dedups_in_order() -> None:
    runs = {"x": {"q": ["a", "b"]}, "y": {"q": ["b", "c"]}}
    assert pairs_to_score(runs) == {"q": ["a", "b", "c"]}


def test_minilm_helps_bm25_only() -> None:
    rows = read("rerank_depth.csv")
    # BM25 0.6605 -> 상위 100개를 다시 매기면 0.6782(BEIR 논문의 BM25 + CE 0.688과 비슷한 자리)
    assert cell(rows, "BM25", 100) == 0.6782
    # dense 0.7127 -> 0.6944, hybrid 0.7305 -> 0.6896: 앞 단계가 강하면 오히려 내린다
    assert (cell(rows, "bge-small cosine", 100), cell(rows, HYBRID, 100)) == (0.6944, 0.6896)
    for base in ("bge-small cosine", HYBRID):
        assert all(cell(rows, base, n) < cell(rows, base, 10, "base_ndcg@10") for n in (10, 100))


def test_oracle_matches_lesson_03() -> None:
    # 같은 후보의 상한은 03의 hybrid_ceiling.csv와 같은 값이다(BM25 100개 0.8878, hybrid 100개 0.9687)
    rows = read("rerank_depth.csv")
    assert cell(rows, "BM25", 100, "oracle_ndcg@10") == 0.8878
    assert cell(rows, HYBRID, 100, "oracle_ndcg@10") == 0.9687


def test_qwen3_reranker_gpu_record() -> None:
    # [GPU 24GB] 기록: hybrid 0.7305 -> 상위 100개를 다시 매기면 0.7830, BM25는 0.6605 -> 0.7551
    rows = read("qwen3_reranker_depth.csv")
    assert cell(rows, HYBRID, 100) == 0.7830
    assert cell(rows, "BM25", 100) == 0.7551
    # 세 앞 단계 모두 후보를 늘릴수록 오른다(10 -> 20 -> 50 -> 100)
    for base in ("BM25", "bge-small cosine", HYBRID):
        vals = [cell(rows, base, n) for n in (10, 20, 50, 100)]
        assert vals == sorted(vals)


def test_qwen3_reranker_token_ids_in_log() -> None:
    # 글: "yes"는 token id 9693, "no"는 2152, vocab 151,669개
    logs = sorted((RESULTS.parent / "logs").glob("*-qwen3-reranker.log"))
    if not logs:
        pytest.skip("GPU 기록이 없다")
    text = logs[-1].read_text()
    assert "yes = 9693, no = 2152" in text
    assert "vocab_size 151,669" in text
