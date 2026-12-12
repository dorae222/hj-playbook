"""「질문과 가까운 문서는 어떤 거리로 골라야 할까?」의 숫자를 지킨다."""

from __future__ import annotations

import numpy as np
import pytest
from dense_toy import DIST_DOCS, DIST_Q, unit
from similarity import angle_degrees, cosine, inner_product, l2_distance, names_in_order, rank_by

NAMES = list(DIST_DOCS)
MAT = np.stack([DIST_DOCS[n] for n in NAMES])


def test_raw_table() -> None:
    # 글의 첫 표: 길이 2.2361/6.3246/4.1231, L2 1.4142/5.0000/2.0000, 내적 4/10/9, cosine 0.8000/0.7071/0.9762
    assert np.linalg.norm(DIST_Q) == pytest.approx(2.2361, abs=1e-4)
    assert np.linalg.norm(MAT, axis=1) == pytest.approx([2.2361, 6.3246, 4.1231], abs=1e-4)
    assert l2_distance(DIST_Q, MAT) == pytest.approx([1.4142, 5.0, 2.0], abs=1e-4)
    assert inner_product(DIST_Q, MAT) == pytest.approx([4.0, 10.0, 9.0])
    assert cosine(DIST_Q, MAT) == pytest.approx([0.8, 0.7071, 0.9762], abs=1e-4)


def test_three_metrics_three_winners() -> None:
    # 글: "L2는 A, 내적은 B, cosine은 C"를 고르고 순서는 ACB, BCA, CAB
    assert "".join(rank_by("l2", DIST_Q, DIST_DOCS)) == "ACB"
    assert "".join(rank_by("ip", DIST_Q, DIST_DOCS)) == "BCA"
    assert "".join(rank_by("cosine", DIST_Q, DIST_DOCS)) == "CAB"


def test_unit_vectors_agree() -> None:
    # 글: 길이를 1로 맞추면 세 순서가 모두 CAB, q = (0.8944, 0.4472), L2 0.6325/0.7654/0.2182
    qn = unit(DIST_Q)
    docs = {k: unit(v) for k, v in DIST_DOCS.items()}
    assert qn == pytest.approx([0.8944, 0.4472], abs=1e-4)
    for metric in ("l2", "ip", "cosine"):
        assert "".join(rank_by(metric, qn, docs)) == "CAB"
    mat = np.stack([docs[n] for n in NAMES])
    assert l2_distance(qn, mat) == pytest.approx([0.6325, 0.7654, 0.2182], abs=1e-4)


def test_l2_squared_is_two_minus_two_cos() -> None:
    # 글: L2^2 = 2 - 2cos가 0.4000, 0.5858, 0.0476
    qn = unit(DIST_Q)
    mat = np.stack([unit(v) for v in DIST_DOCS.values()])
    sq = l2_distance(qn, mat) ** 2
    assert sq == pytest.approx(2 - 2 * cosine(qn, mat))
    assert sq == pytest.approx([0.4, 0.5858, 0.0476], abs=1e-4)


def test_angles() -> None:
    # 글: 각도 A 36.9도, B 45.0도, C 12.5도
    got = [round(angle_degrees(DIST_Q, DIST_DOCS[n]), 1) for n in NAMES]
    assert got == [36.9, 45.0, 12.5]


def test_names_in_order() -> None:
    assert names_in_order([0.8, 0.7071, 0.9762], NAMES) == "CAB"
