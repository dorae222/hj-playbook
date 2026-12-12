"""06 과제의 답을 코드로 확인한다. lesson 폴더에서 python solutions/check.py"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

LESSON = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(LESSON), str(LESSON.parent)]

from block import X_TOY, ffn_params, layer_norm, rms, rms_norm, swiglu_hidden  # noqa: E402
from qk_norm import HEAD2, K_TOY, Q_LAST, head2_attention, softmax  # noqa: E402
from real_block import QWEN3_BLOCK, BlockShape, block_params, model_params  # noqa: E402


def exercise_1() -> None:
    centered = X_TOY - X_TOY.mean()
    # 답: 평균을 뺀 벡터의 RMS 0.7071 = 표준편차, RMSNorm(x - 평균) = LayerNorm(x)
    assert round(float(rms(centered)[0]), 4) == round(float(X_TOY.std()), 4) == 0.7071
    np.testing.assert_allclose(rms_norm(centered), layer_norm(X_TOY), atol=1e-12)
    print("과제 1:", rms_norm(centered).round(3), "=", layer_norm(X_TOY).round(3))


def exercise_2() -> None:
    exact, width = swiglu_hidden(QWEN3_BLOCK.hidden)
    narrow = BlockShape(inter=width)
    saved = model_params() - model_params(narrow)
    relu = ffn_params(1024, 4 * 1024, gated=False)
    # 답: 2,816, layer 14,944,512, 모델 574,029,824, 22,020,096개 감소, ReLU 대비 1.031배와 1.125배
    assert (round(exact, 2), width) == (2730.67, 2816)
    assert (block_params(narrow)["total"], model_params(narrow), saved) == (
        14_944_512,
        574_029_824,
        22_020_096,
    )
    ratios = (ffn_params(1024, width, True) / relu, ffn_params(1024, 3072, True) / relu)
    assert tuple(round(r, 3) for r in ratios) == (1.031, 1.125)
    print(
        f"과제 2: 너비 {width:,}, 모델 {model_params(narrow):,}개(-{saved:,}), ReLU 대비 {ratios[0]:.3f}배"
    )


def exercise_3() -> None:
    s, w = head2_attention(Q_LAST, K_TOY, norm="head")
    # 답: '나는'의 head 2 칸 (0, 0)은 그대로 0, weight (0.141, 0.141, 0.578, 0.141)
    np.testing.assert_allclose(rms_norm(K_TOY[0, HEAD2]), [0, 0])
    np.testing.assert_allclose(w, [0.1406, 0.1406, 0.5783, 0.1406], atol=5e-5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # 0 / 0 경고는 일부러 낸다
        k2 = rms_norm(K_TOY[:, HEAD2], eps=0.0)
        w0 = softmax(k2 @ rms_norm(Q_LAST[HEAD2], eps=0.0) / np.sqrt(2))
    # 답: eps가 0이면 0 / 0 = NaN이 weight 전체로 번진다
    assert np.isnan(k2[0]).all() and np.isnan(w0).all()
    print("과제 3: eps 1e-6", w.round(3), " eps 0", w0)


if __name__ == "__main__":
    exercise_1()
    exercise_2()
    exercise_3()
