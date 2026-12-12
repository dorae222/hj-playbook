"""글 「학습 코드 한 바퀴: forward에서 optimizer.step()까지」의 숫자를 지킨다."""

import numpy as np
import pytest
from train_step import B0, W0, X, Y, first_batch, hand_step, train


def test_data_rule():
    # 데이터 네 행은 y = 2x1 - x2 + 1에서 나왔다(3, 0, 2, 4)
    np.testing.assert_array_equal(2 * X[:, 0] - X[:, 1] + 1, Y)


def test_first_batch_torch():
    t = first_batch()
    # forward: 예측 0.5, 0.5, loss 3.25, grad_fn은 AddmmBackward0과 MseLossBackward0
    np.testing.assert_allclose(t["pred"], [0.5, 0.5])
    assert t["loss"] == pytest.approx(3.25)
    assert t["grad_fns"] == ("AddmmBackward0", "MseLossBackward0")
    # backward 전에는 .grad가 None, 뒤에는 weight.grad [-2.5, 0.5], bias.grad -2.0
    assert t["grad_before"] is None
    np.testing.assert_allclose(t["grad_w"], [-2.5, 0.5])
    assert t["grad_b"] == pytest.approx(-2.0)
    # step 뒤 weight [0.75, 0.45], bias 0.2, zero_grad 뒤 다시 None(set_to_none 기본값)
    np.testing.assert_allclose(t["w"], [0.75, 0.45], atol=1e-6)
    assert t["b"] == pytest.approx(0.2)
    assert t["grad_after"] is None


def test_hand_matches_torch():
    h, t = hand_step(X[:2], Y[:2], W0, B0), first_batch()
    # 손계산 표: gradient = 차(-2.5, 0.5)에 입력을 곱해 더한 것, step 뒤 값이 PyTorch와 같다
    np.testing.assert_allclose(h.grad_w, t["grad_w"], atol=1e-6)
    assert h.grad_b == pytest.approx(t["grad_b"])
    np.testing.assert_allclose(h.w, [0.75, 0.45])
    assert (h.loss, h.b) == pytest.approx((3.25, 0.2))


def test_zero_grad_accumulation():
    on, off = train(1), train(1, zero_grad=False)
    # batch 2의 weight.grad: 있음 [-4.3, -2.45], 없음 [-6.8, -1.95] (= -2.5 + -4.3 꼴로 더해짐)
    np.testing.assert_allclose(on[0]["grads"][1][0], [-4.3, -2.45], atol=1e-5)
    np.testing.assert_allclose(off[0]["grads"][1][0], [-6.8, -1.95], atol=1e-5)
    # bias.grad: -2.45 대 -4.45
    assert (on[0]["grads"][1][1], off[0]["grads"][1][1]) == pytest.approx((-2.45, -4.45))
    # epoch 1 뒤 weight [1.18, 0.695] bias 0.445 대 [1.43, 0.645] bias 0.645
    np.testing.assert_allclose(on[0]["w"] + [on[0]["b"]], [1.18, 0.695, 0.445], atol=1e-5)
    np.testing.assert_allclose(off[0]["w"] + [off[0]["b"]], [1.43, 0.645, 0.645], atol=1e-5)


def test_loss_table():
    on, off = train(200), train(200, zero_grad=False)
    pick = [0, 9, 99, 199]  # epoch 1, 10, 100, 200
    # 글의 표, zero_grad 있음: 2.571, 0.180, 0.00002, 0.00000
    assert [round(on[i]["loss"], d) for i, d in zip(pick, (3, 3, 5, 5), strict=True)] == [
        2.571,
        0.180,
        0.00002,
        0.0,
    ]
    # zero_grad 없음: 2.571, 2.037, 0.671, 3.871 (에러 없이 처음보다 커진다)
    assert [round(off[i]["loss"], 3) for i in pick] == [2.571, 2.037, 0.671, 3.871]


def test_converges_to_rule():
    last = train(200)[-1]
    # 200 epoch 뒤 weight [2.0000, -0.9999], bias 0.9999: 데이터를 만든 식 y = 2x1 - x2 + 1에 닿는다
    np.testing.assert_allclose(last["w"], [2.0, -1.0], atol=2e-4)
    assert last["b"] == pytest.approx(1.0, abs=2e-4)
