"""압축 함수의 불변식. 글의 숫자가 아니라 구현이 지켜야 하는 성질을 본다."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from compress import dequantize_int8, int8_ranges, same_bits, to_bits, to_int8_calibrated
from similarity import score_matrix

RNG = np.random.default_rng(0)
X = RNG.normal(size=(50, 16)).astype(np.float32)
RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_calibrated_roundtrip_error_within_half_step() -> None:
    lo, step = int8_ranges(X)
    codes = to_int8_calibrated(X, lo, step)
    assert codes.dtype == np.int8
    err = np.abs(dequantize_int8(codes, lo, step) - X)
    # floor로 칸을 고르고 가운데로 되돌리므로 오차는 칸 너비의 절반 이하(최댓값은 마지막 칸 끝)
    assert np.all(err <= step * 0.5 + 1e-5)


def test_same_bits_is_dim_minus_hamming() -> None:
    qb, db = to_bits(X[0]), to_bits(X)
    hamming = (qb[None, :] != db).sum(axis=1)
    assert same_bits(qb, db).tolist() == (16 - hamming).tolist()


def test_l2_score_matrix_matches_direct() -> None:
    direct = -np.linalg.norm(X[:3, None, :] - X[None, :, :], axis=-1)
    assert score_matrix("l2", X[:3], X) == pytest.approx(direct, abs=1e-4)


def test_scifact_unit_metrics_agree() -> None:
    # 노트북·README: 길이 1로 맞춘 bge-small 벡터에서 L2, 내적, cosine의 nDCG@10이 모두 0.7127
    path = RESULTS / "dense_metrics.csv"
    if not path.exists():
        pytest.skip("python run.py scifact를 먼저 돌린다")
    rows = [r for r in csv.DictReader(path.open()) if r["vectors"] == "unit"]
    assert {r["ndcg@10"] for r in rows} == {"0.7127"}
