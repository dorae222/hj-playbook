"""RMSNorm, SwiGLU, block 한 번의 값이 글 「요즘 Transformer block은 무엇이 바뀌었을까? (RMSNorm과 SwiGLU)」와 같은지 지킨다."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from block import (
    W_DOWN,
    W_GATE,
    W_UP,
    X_TOY,
    ffn_params,
    layer_norm,
    rms,
    rms_norm,
    silu,
    swiglu,
    swiglu_hidden,
    toy_block,
)
from real_block import BlockShape, block_params


def test_layer_norm_and_rms_norm():
    # 글: x = (1, 0, 2, 1)의 평균 1, 표준편차 0.707, LayerNorm (0, -1.414, 1.414, 0)
    assert X_TOY.mean() == 1.0 and round(X_TOY.std(), 4) == 0.7071
    np.testing.assert_allclose(layer_norm(X_TOY), [0, -1.4142, 1.4142, 0], atol=5e-5)
    # 글: RMS 1.2247, RMSNorm (0.8165, 0, 1.633, 0.8165), 원소마다 0.8165를 곱한 것(방향 그대로)
    assert round(float(rms(X_TOY)[0]), 4) == 1.2247
    np.testing.assert_allclose(rms_norm(X_TOY), [0.8165, 0, 1.633, 0.8165], atol=5e-5)
    # 글: 두 출력 모두 RMS가 1
    np.testing.assert_allclose([rms(layer_norm(X_TOY))[0], rms(rms_norm(X_TOY))[0]], 1.0, atol=1e-5)


def test_shift_and_scale():
    # 글: x + 1이면 LayerNorm은 그대로, RMSNorm은 (0.943, 0.471, 1.414, 0.943)으로 바뀐다
    np.testing.assert_allclose(layer_norm(X_TOY + 1), layer_norm(X_TOY), atol=1e-6)
    np.testing.assert_allclose(rms_norm(X_TOY + 1), [0.943, 0.471, 1.414, 0.943], atol=5e-4)
    # 글: x × 3이면 둘 다 그대로
    # (eps 1e-6 때문에 1e-5 안에서만 같다)
    np.testing.assert_allclose(rms_norm(3 * X_TOY), rms_norm(X_TOY), atol=1e-5)
    np.testing.assert_allclose(layer_norm(3 * X_TOY), layer_norm(X_TOY), atol=1e-5)


@pytest.mark.parametrize(
    ("g", "expected"),
    [(-4.0, -0.072), (-2.0, -0.238), (-1.0, -0.269), (0.0, 0.0), (1.0, 0.731), (2.0, 1.762)],
)
def test_silu_table(g, expected):
    # 글의 gate 값 표: SiLU(g) = g σ(g)
    assert round(float(silu(np.array(g))), 3) == expected


def test_silu_minimum():
    # 글: SiLU의 가장 작은 값은 g = -1.278에서 -0.278
    grid = np.round(np.arange(-4.0, 0.0, 0.001), 3)
    i = silu(grid).argmin()
    assert (grid[i], round(float(silu(grid)[i]), 3)) == (-1.278, -0.278)


def test_toy_block():
    r = toy_block()
    # 글: h = (2, 0, 1, 2), FFN 입력 u = RMSNorm(h) = (1.333, 0, 0.667, 1.333)
    np.testing.assert_allclose(r["h"], [2, 0, 1, 2])
    np.testing.assert_allclose(r["u"], [1.3333, 0, 0.6667, 1.3333], atol=5e-5)
    # 글의 표: gate g, up v, SiLU(g) × v
    np.testing.assert_allclose(r["g"], [2, -2, 0.667, -0.667], atol=5e-4)
    np.testing.assert_allclose(r["v"], [1.333, 2, -1.333, 1.333], atol=5e-4)
    np.testing.assert_allclose(r["p"], [2.349, -0.477, -0.587, -0.302], atol=5e-4)
    # 글: FFN 출력 (1.325, -0.532, -0.444, 0.936), block 출력 (3.325, -0.532, 0.556, 2.936)
    np.testing.assert_allclose(r["out"], [1.325, -0.532, -0.444, 0.936], atol=5e-4)
    np.testing.assert_allclose(r["block_out"], [3.325, -0.532, 0.556, 2.936], atol=5e-4)
    # 글: ReLU였다면 음수인 gate 값(2번, 4번)은 0
    np.testing.assert_allclose(np.maximum(r["g"], 0), [2, 0, 0.667, 0], atol=5e-4)


def test_ffn_params_and_olmo2():
    # 글: ReLU FFN 6차원 48개, SwiGLU FFN 4차원(2/3) 48개
    assert ffn_params(4, 6, gated=False) == ffn_params(4, 4, gated=True) == 48
    # 글: 8/3 × 4096 = 10922.67 -> 128의 배수로 올려 11,008(OLMo 2 7B의 intermediate_size)
    exact, rounded = swiglu_hidden(4096)
    assert (round(exact, 2), rounded) == (10922.67, 11008)
    # 글: SwiGLU 135,266,304 대 ReLU(4d) 134,217,728, 1.0078배
    swi, relu = ffn_params(4096, 11008, gated=True), ffn_params(4096, 4 * 4096, gated=False)
    assert (swi, relu, round(swi / relu, 4)) == (135_266_304, 134_217_728, 1.0078)
    # 글: OLMo 2 block 하나 202,391,552(attention 67,108,864, RMSNorm 4개 16,384), FFN 66.8%
    olmo = block_params(BlockShape(hidden=4096, heads=32, kv_heads=32, head_dim=128, inter=11008))
    total = olmo["attention"] + olmo["mlp"] + 4 * 4096  # OLMo 2는 q_norm, k_norm이 4096칸
    assert (olmo["attention"], total, round(100 * olmo["mlp"] / total, 1)) == (
        67_108_864,
        202_391_552,
        66.8,
    )


def test_matches_torch():
    x = torch.tensor(np.stack([X_TOY, X_TOY + 1]))
    # PyTorch의 F.rms_norm, F.layer_norm, F.silu가 손계산과 같다
    np.testing.assert_allclose(F.rms_norm(x, (4,), eps=1e-6).numpy(), rms_norm(x.numpy()))
    np.testing.assert_allclose(F.layer_norm(x, (4,), eps=1e-6).numpy(), layer_norm(x.numpy()))
    u = torch.tensor(toy_block()["u"])
    lin = [torch.tensor(w) for w in (W_GATE, W_UP, W_DOWN)]
    out = F.linear(F.silu(F.linear(u, lin[0])) * F.linear(u, lin[1]), lin[2])
    np.testing.assert_allclose(out.numpy(), swiglu(u.numpy(), W_GATE, W_UP, W_DOWN)["out"])
