"""embedding.py가 글 「token id는 어떻게 벡터가 될까?」의 숫자를 내는지 지킨다."""

import numpy as np
import torch
from embedding import (
    GPT2_DIM,
    GPT2_VOCAB,
    GRAD_IDS,
    GRAD_LR,
    GRAD_OUT,
    TOY_E,
    cosine_matrix,
    embedding_grad,
    embedding_params,
    lookup,
    one_hot,
    sgd_step,
)

GPT2_WORDS = {"Ġcat": 3797, "Ġdog": 3290, "Ġcar": 1097, "Ġtruck": 7779}  # 글의 GPT-2 token id


def test_lookup_equals_one_hot_matmul():
    ids = [2, 0, 3, 1]  # 글: 고양이, 강아지, 트럭, 자동차
    rows = lookup(TOY_E, ids)
    # 글: id 2의 행 [0.7, 0.7, 0, 0.1]이 맨 앞에 온다
    np.testing.assert_allclose(rows[0], [0.7, 0.7, 0.0, 0.1])
    # 행 꺼내기 = one-hot @ E(완전히 같다)
    np.testing.assert_array_equal(rows, one_hot(ids, 4) @ TOY_E)


def test_cosine_table_from_post():
    cos = cosine_matrix(TOY_E)
    expected = [
        [1.000, 0.144, 0.980, 0.158],
        [0.144, 1.000, 0.117, 0.981],
        [0.980, 0.117, 1.000, 0.130],
        [0.158, 0.981, 0.130, 1.000],
    ]
    # 글의 cosine 표(소수 셋째 자리)
    np.testing.assert_allclose(cos, expected, atol=5e-4)
    # 고양이(2)와 가장 가까운 token은 id로 가장 먼 강아지(0)
    assert int(np.argsort(cos[2])[-2]) == 0


def test_gradient_lands_only_on_used_rows():
    grad = embedding_grad(GRAD_IDS, GRAD_OUT, 4)
    # 글: 강아지 행은 위치 1의 gradient 그대로
    np.testing.assert_allclose(grad[0], [0.2, 0.1, -0.1, 0.0], atol=1e-7)
    # 글: 고양이 행은 위치 0과 2의 합 [-0.2, -0.1, 0.2, 0.4]
    np.testing.assert_allclose(grad[2], [-0.2, -0.1, 0.2, 0.4], atol=1e-7)
    # 입력에 없는 자동차, 트럭 행은 0
    assert not grad[[1, 3]].any()
    # 글: lr 0.5 SGD 한 step 뒤 바뀐 행은 강아지, 고양이뿐
    changed = np.flatnonzero((sgd_step(TOY_E, grad, GRAD_LR) != TOY_E).any(axis=1))
    assert changed.tolist() == [0, 2]


def test_torch_embedding_gives_same_grad():
    emb = torch.nn.Embedding(4, 4)
    emb.weight.data = torch.from_numpy(TOY_E.copy())
    out = emb(torch.tensor(GRAD_IDS))
    out.backward(torch.from_numpy(GRAD_OUT))
    # PyTorch의 nn.Embedding도 같은 행을 꺼내고 같은 gradient를 쌓는다
    np.testing.assert_array_equal(out.detach().numpy(), lookup(TOY_E, GRAD_IDS))
    np.testing.assert_allclose(emb.weight.grad.numpy(), embedding_grad(GRAD_IDS, GRAD_OUT, 4))


def test_gpt2_embedding_size():
    # 글: nn.Embedding(50257, 768)의 parameter 38,597,376개
    assert embedding_params(GPT2_VOCAB, GPT2_DIM) == 38_597_376
    # 글: 모델 전체 124,439,808개의 31.0%
    assert round(38_597_376 / 124_439_808 * 100, 1) == 31.0


def test_gpt2_cosine_from_post(gpt2_dir):
    from safetensors_reader import read_header, read_tensor

    path = gpt2_dir / "model.safetensors"
    _, _, infos = read_header(path)
    table = read_tensor(path, infos["wte.weight"])
    # wte 모양은 config의 [vocab_size, n_embd]
    assert table.shape == (GPT2_VOCAB, GPT2_DIM)
    cos = cosine_matrix(lookup(table, list(GPT2_WORDS.values())))
    # 글: ␣cat-␣dog 0.550, ␣cat-␣car 0.381, ␣cat-␣truck 0.269, ␣car-␣truck 0.540
    np.testing.assert_allclose(cos[0, 1:], [0.550, 0.381, 0.269], atol=5e-4)
    np.testing.assert_allclose(cos[2, 3], 0.540, atol=5e-4)
    # 글: ␣cat과 무작위 token 2,000개(seed 0)의 cosine 평균 0.204
    unit = table / np.linalg.norm(table, axis=1, keepdims=True)
    sample = np.random.default_rng(0).choice(GPT2_VOCAB, size=2000, replace=False)
    assert round(float((unit[sample] @ unit[3797]).mean()), 3) == 0.204
