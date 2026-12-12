"""SciFact judge 실험의 숫자(README와 노트북의 표). results/*.csv가 없으면 건너뛴다."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read(name: str) -> list[dict]:
    path = RESULTS / name
    if not path.exists():
        pytest.skip(f"{name}이 없다. run.py scifact를 먼저 돌린다")
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def acc(rows: list[dict], judge: str, kind: str) -> float:
    return round(
        float(next(r for r in rows if r["judge"] == judge and r["kind"] == kind)["accuracy"]), 4
    )


def test_pair_counts() -> None:
    # README: dev 근거 문장 366개, weak 732개, strong 366개
    rows = read("judge_accuracy.csv")
    got = {r["kind"]: int(r["pairs"]) for r in rows if r["judge"] == "word overlap"}
    assert got == {"positive": 366, "weak": 732, "strong": 366}


def test_word_overlap_judge() -> None:
    # README 표: 단어 겹침 judge는 positive 0.8497, weak 0.9167, strong 0.3716
    rows = read("judge_accuracy.csv")
    got = [acc(rows, "word overlap", k) for k in ("positive", "weak", "strong")]
    assert got == [0.8497, 0.9167, 0.3716]


def test_strong_negatives_change_judge() -> None:
    # README 표: weak로만 학습하면 strong 0.4836, strong을 넣으면 0.7787(positive는 0.8361 -> 0.5519)
    rows = read("judge_accuracy.csv")
    weak = [acc(rows, "trained on weak", k) for k in ("positive", "weak", "strong")]
    both = [acc(rows, "trained on weak+strong", k) for k in ("positive", "weak", "strong")]
    assert weak == [0.8361, 0.9959, 0.4836]
    assert both == [0.5519, 1.0, 0.7787]


def cell(rows: list[dict], system: str, judge: str, col: str) -> float:
    r = next(x for x in rows if x["system"] == system and x["judge"] == judge)
    return round(float(r[col]), 4)


def test_true_context_relevance() -> None:
    # README: 1위 문장이 근거 문장인 비율 BM25 0.3777, bge-small 0.4096
    rows = read("system_cr.csv")
    assert cell(rows, "BM25", "word overlap", "true_cr") == 0.3777
    assert cell(rows, "bge-small cosine", "word overlap", "true_cr") == 0.4096


def test_judges_overestimate() -> None:
    # README 표: judge 평균은 실제보다 크다. weak 학습 0.8723/1.0, weak+strong 0.633/0.9362
    rows = read("system_cr.csv")
    assert cell(rows, "BM25", "trained on weak", "judge_cr") == 0.8723
    assert cell(rows, "bge-small cosine", "trained on weak", "judge_cr") == 1.0
    assert cell(rows, "BM25", "trained on weak+strong", "judge_cr") == 0.633
    assert cell(rows, "bge-small cosine", "trained on weak+strong", "judge_cr") == 0.9362
    assert all(float(r["judge_cr"]) > float(r["true_cr"]) for r in rows)


def test_ppi_brings_back() -> None:
    # README 표: 사람 라벨 50개로 보정하면 weak+strong judge 0.3087/0.4203, 구간이 실제 값을 품는다
    rows = read("system_cr.csv")
    assert cell(rows, "BM25", "trained on weak+strong", "ppi_cr") == 0.3087
    assert cell(rows, "bge-small cosine", "trained on weak+strong", "ppi_cr") == 0.4203
    for r in rows:
        assert float(r["ppi_low"]) <= float(r["true_cr"]) <= float(r["ppi_high"])
