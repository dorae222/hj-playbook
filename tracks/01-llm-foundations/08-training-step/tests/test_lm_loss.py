"""언어 모델의 next-token cross-entropy: lesson 07 예제의 loss와 gradient를 지킨다."""

import numpy as np
import pytest
import torch
from lm_loss import (
    E_TOY,
    H_TOY,
    TARGETS,
    ce_grad,
    cross_entropy,
    head_step,
    lm_logits,
    shift_for_next_token,
)


def test_shift():
    # token 4개면 문제는 3개: 위치 0, 1, 2가 각각 ids[1], ids[2], ids[3]을 맞힌다
    pos, targets = shift_for_next_token(np.array([10, 11, 12, 13]))
    assert pos.tolist() == [0, 1, 2] and targets.tolist() == [11, 12, 13]
    # 예제의 정답은 밥을(2), 먹었다(4), <eos>(0)
    assert TARGETS.tolist() == [2, 4, 0]


def test_toy_loss():
    logits = lm_logits(H_TOY, E_TOY)
    # 정답 확률 0.624, 0.905, 0.848의 -log 평균 = 0.245
    p = np.array([0.6241, 0.9052, 0.8480])
    assert cross_entropy(logits, TARGETS) == pytest.approx(-np.log(p).mean(), abs=1e-4)
    assert round(cross_entropy(logits, TARGETS), 3) == 0.245
    # 모든 token을 1/5로 두면(logits가 모두 같으면) log 5 = 1.609
    assert round(cross_entropy(np.zeros((3, 5)), TARGETS), 3) == round(np.log(5), 3) == 1.609


def test_matches_torch():
    logits = lm_logits(H_TOY, E_TOY)
    t = torch.tensor(logits, requires_grad=True)
    loss = torch.nn.functional.cross_entropy(t, torch.tensor(TARGETS))
    loss.backward()
    # 손으로 쓴 loss와 gradient (p - one_hot)/N이 PyTorch autograd와 같다
    assert loss.item() == pytest.approx(cross_entropy(logits, TARGETS))
    np.testing.assert_allclose(t.grad.numpy(), ce_grad(logits, TARGETS), atol=1e-12)


def test_head_step_lowers_loss():
    before, after, new_e = head_step(1.0)
    # LM head만 lr 1.0으로 한 step: loss 0.245 -> 0.186
    assert (round(before, 3), round(after, 3)) == (0.245, 0.186)
    # gradient는 E와 같은 [vocab 5, hidden 4] 모양이다
    assert new_e.shape == E_TOY.shape
