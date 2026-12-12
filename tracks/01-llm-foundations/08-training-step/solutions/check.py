"""08 과제의 답을 코드로 확인한다. lesson 폴더에서 python solutions/check.py"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

LESSON = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(LESSON), str(LESSON.parent)]

import train_step  # noqa: E402
from step_log import parse  # noqa: E402
from train_step import B0, W0, X, Y, hand_step  # noqa: E402

FLOAT32_BYTES = 4
ADAM_STATES = 2  # exp_avg, exp_avg_sq
QWEN3_PARAMS = 596_049_920  # lesson 06 model_params(Qwen3-0.6B)
GIB = 2**30


def losses(lr: float, epochs: int) -> list[float]:
    """lr만 바꿔 train을 돌린 epoch별 평균 loss."""
    train_step.LR = lr
    try:
        return [h["loss"] for h in train_step.train(epochs)]
    finally:
        train_step.LR = 0.1  # 글의 값으로 되돌린다


def exercise_1() -> None:
    pick = (0, 9, 49)
    l3, l5 = losses(0.3, 50), losses(0.5, 50)
    # 답: lr 0.3은 1.7106, 0.0115, 0.0000으로 빨리 내려가고 lr 0.5는 2.0156, 10.4909로 터진다
    assert [round(l3[i], 4) for i in pick] == [1.7106, 0.0115, 0.0]
    assert [round(l5[i], 4) for i in pick[:2]] == [2.0156, 10.4909] and l5[49] > 1e8
    burst = [lr / 100 for lr in range(40, 50) if (h := losses(lr / 100, 200))[-1] > h[0]]
    # 답: 0.47부터 200 epoch 뒤 loss가 처음보다 크다
    assert burst[0] == 0.47
    print(
        f"과제 1: lr 0.3 epoch 50 {l3[49]:.4f}, lr 0.5 epoch 50 {l5[49]:.3g}, 터지는 lr {burst[0]}"
    )


def exercise_2() -> None:
    g1, g2 = hand_step(X[:2], Y[:2], W0, B0), hand_step(X[2:], Y[2:], W0, B0)
    full = hand_step(X, Y, W0, B0)
    acc_w, acc_b = (g1.grad_w + g2.grad_w) / 2, (g1.grad_b + g2.grad_b) / 2
    # 답: batch 2의 gradient [-6, -3.5], -3.5, 평균 [-4.25, -1.5], -2.75 = 4행 한 batch
    np.testing.assert_allclose(g2.grad_w, [-6.0, -3.5])
    np.testing.assert_allclose([*acc_w, acc_b], [*full.grad_w, full.grad_b])
    np.testing.assert_allclose([*acc_w, acc_b], [-4.25, -1.5, -2.75])
    print(
        f"과제 2: 누적 평균 {acc_w.tolist()} {acc_b}, 한 batch {full.grad_w.tolist()} {full.grad_b}"
    )


def exercise_3() -> None:
    log = parse()
    total = log.weights_mib + log.grad_mib + log.adam_mib
    per_param = FLOAT32_BYTES * (1 + 1 + ADAM_STATES)
    # 답: 9,095.1 MiB(기록 합), parameter당 16 byte, 596,049,920 × 16 = 9,095.0 MiB
    assert round(total, 1) == 9095.1 and per_param == 16
    assert round(QWEN3_PARAMS * per_param / 2**20, 1) == 9095.0
    activation = log.gpu_mib["forward+loss"] - log.weights_mib
    # 답: 최대 할당과의 차이 약 2,300 MiB. activation은 179.6 MiB뿐이고,
    # 최대 할당은 step 뒤 할당 + weight 한 벌(step 중 임시 버퍼)과 1 MiB 안에서 같다
    assert round(log.peak_mib - total) == 2300 and round(activation, 1) == 179.6
    assert abs(log.peak_mib - (log.gpu_mib["step"] + log.weights_mib)) < 1
    # 답: 24 GiB에 parameter당 16 byte면 약 16.1억 개, 임시 버퍼까지 20 byte면 약 12.9억 개
    assert round(24 * GIB / per_param / 1e8, 1) == 16.1
    assert round(24 * GIB / (per_param + FLOAT32_BYTES) / 1e8, 1) == 12.9
    print(f"과제 3: {total:.1f} MiB, activation {activation:.1f} MiB, 24 GiB 상한 약 16.1억 개")


if __name__ == "__main__":
    exercise_1()
    exercise_2()
    exercise_3()
    print("OK")
