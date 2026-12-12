"""글 「loss.backward()를 부르면 무슨 일이 일어날까? (grad_fn과 계산 그래프)」의 출력을 지킨다."""

import pytest
import torch
from autograd_graph import backward_order, first_loss, walk


def test_leaf_and_grad_fn():
    model, x, pred, loss = first_loss()
    # x, weight, bias는 leaf이고 grad_fn이 없다. x만 requires_grad가 False
    assert (x.is_leaf, x.requires_grad, x.grad_fn) == (True, False, None)
    assert model.weight.is_leaf and model.weight.requires_grad and model.weight.grad_fn is None
    # pred와 loss는 연산의 결과라 leaf가 아니고 grad_fn을 단다
    assert not pred.is_leaf and type(pred.grad_fn).__name__ == "AddmmBackward0"
    assert not loss.is_leaf and type(loss.grad_fn).__name__ == "MseLossBackward0"
    assert loss.item() == pytest.approx(3.25)


def test_graph_tree():
    model, _, _, loss = first_loss()
    names = {id(model.weight): "weight", id(model.bias): "bias"}
    # 글의 [2]: Addmm의 next_functions는 (bias의 AccumulateGrad, x 자리 None, TBackward0)
    assert walk(loss.grad_fn, names) == [
        "MseLossBackward0",
        "    AddmmBackward0",
        "        AccumulateGrad(bias)",
        "        None",
        "        TBackward0",
        "            AccumulateGrad(weight)",
        "    None",
    ]


def test_backward_order_and_grads():
    model, _, _, loss = first_loss()
    # 글의 [3]: 지나간 순서
    assert backward_order(model, loss) == [
        "MseLossBackward0",
        "AddmmBackward0",
        "AccumulateGrad(bias)",
        "TBackward0",
        "AccumulateGrad(weight)",
    ]
    # 다 지나가면 weight.grad [-2.5, 0.5], bias.grad -2.0
    assert model.weight.grad.flatten().tolist() == pytest.approx([-2.5, 0.5])
    assert model.bias.grad.item() == pytest.approx(-2.0)


def test_graph_freed_after_backward():
    _, _, _, loss = first_loss()
    loss.backward()
    # 글의 [5]: backward가 끝나면 저장한 값을 버리므로 두 번째 backward는 RuntimeError
    with pytest.raises(RuntimeError, match="backward through the graph a second time"):
        loss.backward()


def test_retain_graph_accumulates():
    model, _, _, loss = first_loss()
    loss.backward(retain_graph=True)
    loss.backward()
    # retain_graph=True면 두 번 돌고 .grad가 더해져 [-5.0, 1.0], -4.0
    assert model.weight.grad.flatten().tolist() == pytest.approx([-5.0, 1.0])
    assert model.bias.grad.item() == pytest.approx(-4.0)


def test_new_graph_each_forward_and_no_grad():
    model, x, _, loss1 = first_loss()
    _, _, _, loss2 = first_loss()
    # forward마다 그래프가 새로 생긴다(같은 loss 값, 다른 grad_fn 객체)
    assert loss1.item() == loss2.item() and loss1.grad_fn is not loss2.grad_fn
    with torch.no_grad():
        out = model(x)
    # no_grad 안의 forward는 그래프를 만들지 않는다
    assert (out.requires_grad, out.grad_fn) == (False, None)
