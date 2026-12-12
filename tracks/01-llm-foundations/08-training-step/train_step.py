"""학습 루프 다섯 줄(forward, loss, backward, step, zero_grad)을 parameter 3개짜리 모델로 따라간다.

글의 예제 그대로다. 데이터 4행(y = 2x1 - x2 + 1), nn.Linear(2, 1), MSE, SGD lr 0.1, batch 2.
weight [0.5, 0.5], bias 0으로 시작한다(nn.Linear는 원래 난수로 초기화한다).
같은 한 step을 numpy 손계산(gradient 식을 직접 씀)과 PyTorch(autograd)로 낸다.

실제: PyTorch 튜토리얼 "Optimizing Model Parameters"의 train_loop
https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html
줄인 것: 데이터를 섞지 않음, 평가 루프 없음.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]])
Y = np.array([3.0, 0.0, 2.0, 4.0])  # y = 2*x1 - x2 + 1
W0 = np.array([0.5, 0.5])  # 손으로 따라가려고 정한 처음 값
B0 = 0.0
LR = 0.1
BATCH = 2  # epoch 하나에 루프가 두 바퀴


@dataclass
class HandStep:
    """numpy로 계산한 한 step."""

    pred: np.ndarray
    loss: float
    grad_w: np.ndarray
    grad_b: float
    w: np.ndarray  # step 뒤
    b: float


def hand_step(x: np.ndarray, y: np.ndarray, w: np.ndarray, b: float, lr: float = LR) -> HandStep:
    """MSE 선형 모델의 한 step을 손으로. dL/dpred = 2(pred - y)/N, grad_w = x^T dL/dpred."""
    pred = x @ w + b  # [N]
    err = pred - y
    d_pred = 2 * err / len(y)  # 평균 제곱의 미분
    grad_w, grad_b = d_pred @ x, float(d_pred.sum())
    return HandStep(pred, float(np.mean(err**2)), grad_w, grad_b, w - lr * grad_w, b - lr * grad_b)


def make_model() -> nn.Linear:
    """nn.Linear(2, 1)을 만들고 weight [0.5, 0.5], bias 0으로 덮어쓴다."""
    model = nn.Linear(2, 1)
    with torch.no_grad():
        model.weight.copy_(torch.tensor(W0[None], dtype=torch.float32))
        model.bias.fill_(B0)
    return model


def make_loader() -> DataLoader:
    """데이터 4행을 batch 2개로. 섞지 않으므로 첫 batch는 행 0, 1이다."""
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(Y[:, None]).float())
    return DataLoader(ds, batch_size=BATCH, shuffle=False)


def first_batch() -> dict:
    """첫 batch 한 바퀴를 PyTorch로 돌리고 줄마다 값을 남긴다."""
    model, loss_fn = make_model(), nn.MSELoss()
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    xb, yb = next(iter(make_loader()))
    pred = model(xb)  # 1. forward
    loss = loss_fn(pred, yb)  # 2. loss
    rec = {"pred": pred.detach().flatten().numpy(), "loss": loss.item()}
    rec["grad_fns"] = (type(pred.grad_fn).__name__, type(loss.grad_fn).__name__)
    rec["grad_before"] = model.weight.grad
    loss.backward()  # 3. backward: .grad를 채운다
    rec["grad_w"] = model.weight.grad.flatten().numpy().copy()
    rec["grad_b"] = model.bias.grad.item()
    opt.step()  # 4. step: θ ← θ - lr·grad
    rec["w"], rec["b"] = model.weight.detach().flatten().numpy().copy(), model.bias.item()
    opt.zero_grad()  # 5. zero_grad: 기본값 set_to_none=True라 None이 된다
    rec["grad_after"] = model.weight.grad
    return rec


def train(epochs: int, zero_grad: bool = True) -> list[dict]:
    """epoch마다 평균 loss(batch loss의 평균), weight, bias, batch마다 gradient를 남긴다."""
    model, loss_fn, loader = make_model(), nn.MSELoss(), make_loader()
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    history = []
    for _ in range(epochs):
        total, grads = 0.0, []
        for xb, yb in loader:
            loss = loss_fn(model(xb), yb)
            loss.backward()
            grads.append((model.weight.grad.flatten().tolist(), model.bias.grad.item()))
            opt.step()
            if zero_grad:  # 빼면 다음 batch의 backward가 지난 gradient 위에 더한다
                opt.zero_grad()
            total += loss.item()
        w = model.weight.detach().flatten().tolist()
        history.append(
            {"loss": total / len(loader), "w": w, "b": model.bias.item(), "grads": grads}
        )
    return history
