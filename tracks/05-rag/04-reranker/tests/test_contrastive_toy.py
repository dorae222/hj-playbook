"""멀티모달 embedding 글(「글, 이미지, 영상을 한 벡터 공간에서 찾으려면 무엇을 학습할까?」)의 숫자를 지킨다."""

from __future__ import annotations

import contrastive_toy as ct
import numpy as np
import pytest


def test_cosine_table_before_training() -> None:
    # 글의 4x4 표. 짝이 1위인 행은 버스 사진 하나뿐
    expected = [
        [0.71, 0.77, 0.70, 0.95],
        [0.53, 0.75, 0.76, 0.55],
        [0.79, 0.40, 0.80, 0.52],
        [0.78, 0.82, 0.97, 0.94],
    ]
    s = ct.cosine_table()
    assert np.round(s, 2).tolist() == expected
    assert ct.diagonal_hits(s) == 1


def test_temperature_on_bus_row() -> None:
    # 글: tau 1이면 짝 0.294 대 강아지 사진 0.289, tau 0.02면 0.679
    s = ct.cosine_table()
    p1 = ct.softmax(s[2], 1.0)
    assert (round(p1[2], 3), round(p1[0], 3)) == (0.294, 0.289)
    assert round(ct.softmax(s[2], 0.02)[2], 3) == 0.679


def test_info_nce_before_training() -> None:
    # 글: "짖는 강아지" 행에서 강아지 사진의 확률 0.068, loss 2.685, 네 행 평균 1.304
    s = ct.cosine_table()
    p = ct.softmax(s[0], ct.TAU)
    assert round(p[0], 3) == 0.068
    assert round(-np.log(p[0]), 3) == 2.685
    assert round(ct.mean_loss(s), 3) == 1.304


@pytest.mark.parametrize(
    ("steps", "loss", "hits", "dog_clip"),
    [(0, 1.304, 1, 0.95), (10, 0.064, 4, 0.68), (50, 0.009, 4, 0.48), (200, 0.002, 4, 0.32)],
)
def test_info_nce_steps(steps: int, loss: float, hits: int, dog_clip: float) -> None:
    # 글의 step 표: 평균 loss, 맞힌 행, "짖는 강아지"와 강아지 클립의 cosine
    s, _, _ = ct.train("InfoNCE", steps)
    assert round(ct.mean_loss(s), 3) == loss
    assert ct.diagonal_hits(s) == hits
    assert round(float(s[0, 3]), 2) == dog_clip


def test_ten_steps_probabilities() -> None:
    # 글: 10 step 뒤 강아지 사진 0.953, 강아지 클립 0.044
    s, _, _ = ct.train("InfoNCE", 10)
    p = ct.softmax(s[0], ct.TAU)
    assert (round(p[0], 3), round(p[3], 3)) == (0.953, 0.044)


@pytest.mark.parametrize(
    ("kind", "query_clip", "photo_clip"),
    [("InfoNCE", 0.32, 0.28), ("mask", 0.32, 0.27), ("multi", 0.98, 0.81)],
)
def test_three_losses_after_200_steps(kind: str, query_clip: float, photo_clip: float) -> None:
    # 글의 표: "짖는 강아지"-강아지 클립, 강아지 사진-강아지 클립
    s, du, _ = ct.train(kind, 200)
    assert round(float(s[0, 3]), 2) == query_clip
    assert round(float(du[0] @ du[3]), 2) == photo_clip


def test_mask_drops_only_first_step() -> None:
    # 글: mask는 첫 step에만 강아지 클립(q1 행의 d4)을 뺐다
    _, _, drops = ct.train("mask", 200)
    assert drops[0] == {0: [3]}
    assert all(not d for d in drops[1:])
