"""loss.backward()가 따라가는 계산 그래프(grad_fn, next_functions)를 꺼내 본다.

train_step.py의 첫 batch와 같은 계산이다. pred = x W^T + b(AddmmBackward0), loss = MSE(MseLossBackward0).
backward는 loss.grad_fn에서 시작해 next_functions를 따라 내려가고, leaf인 weight와 bias에서는
AccumulateGrad가 .grad에 더한다.

실제: https://docs.pytorch.org/docs/stable/notes/autograd.html
줄인 것: 노드 이름만 본다(C++ 노드의 내부 구현은 보지 않는다).
"""

from __future__ import annotations

import torch
from torch import nn
from train_step import X, Y, make_model


def first_loss() -> tuple[nn.Linear, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(model, x, pred, loss). 첫 batch(행 0, 1)에 forward와 loss까지만 한다."""
    model = make_model()
    x = torch.tensor(X[:2], dtype=torch.float32)
    y = torch.tensor(Y[:2, None], dtype=torch.float32)
    pred = model(x)
    return model, x, pred, nn.functional.mse_loss(pred, y)


def node_name(node, names: dict[int, str]) -> str:
    """노드 이름. AccumulateGrad면 어느 parameter의 것인지 붙인다."""
    if node is None:
        return "None"
    label = type(node).__name__
    if hasattr(node, "variable"):  # AccumulateGrad는 자기가 채울 leaf tensor를 들고 있다
        label += f"({names[id(node.variable)]})"
    return label


def walk(node, names: dict[int, str], depth: int = 0) -> list[str]:
    """grad_fn에서 next_functions를 깊이 우선으로 따라가며 들여쓴 줄 목록을 만든다."""
    lines = ["    " * depth + node_name(node, names)]
    if node is not None:
        for child, _ in node.next_functions:
            lines += walk(child, names, depth + 1)
    return lines


def backward_order(model: nn.Linear, loss: torch.Tensor) -> list[str]:
    """backward 동안 노드가 실행되는 순서. 노드마다 hook을 걸어 불린 차례를 적는다."""
    names = {id(model.weight): "weight", id(model.bias): "bias"}
    order: list[str] = []
    seen, stack = set(), [loss.grad_fn]
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        node.register_hook(lambda _gi, _go, n=node: order.append(node_name(n, names)))
        stack += [child for child, _ in node.next_functions]
    loss.backward()
    return order
