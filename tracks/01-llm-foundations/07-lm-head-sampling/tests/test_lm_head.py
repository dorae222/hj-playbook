"""글 「마지막 hidden state는 어떻게 다음 token이 될까?」의 숫자를 지킨다."""

import numpy as np
import torch
from lm_head import (
    ANSWERS,
    E_TOY,
    GPT2_HEAD,
    H_TOY,
    INPUTS,
    QWEN25_05B_HEAD,
    VOCAB,
    W_CLS,
    dot_terms,
    lm_logits,
    logits_bytes,
    softmax,
)

# 앞 글(다음 token의 확률)의 logits 표에서 "나는", "밥을", "먹었다" 뒤의 세 행
A1_LOGITS = np.array([[-1, -1, 2, 1, 0], [0, -1, -1, -1, 3], [3, 1, -1, -1, -2]], dtype=float)


def test_last_position_logits():
    h = H_TOY[-1]
    # 글의 내적 줄: <eos> 행과의 내적이 3, 먹었다 행과는 -2
    assert dot_terms(h, E_TOY[0]) == "(-1)(-1) + (-1)(-1) + (1)(1) + (-1)(0) = 3"
    # 글의 표: logits (3, 1, -1, -1, -2)
    np.testing.assert_array_equal(lm_logits(h, E_TOY), [3, 1, -1, -1, -2])


def test_last_position_probs():
    p = softmax(lm_logits(H_TOY[-1], E_TOY))
    # 글의 표: 확률 0.848, 0.115, 0.016, 0.016, 0.006
    np.testing.assert_allclose(p, [0.848, 0.115, 0.016, 0.016, 0.006], atol=5e-4)
    # logit 차이 2 -> 확률 비 e^2 = 7.389
    assert round(p[0] / p[1], 3) == round(float(np.exp(2)), 3) == 7.389


def test_logits_matrix_is_previous_table():
    # 세 위치를 한 번에: [3, 4] @ [4, 5] = [3, 5]이고, 앞 글의 logits 표와 같다
    logits = lm_logits(H_TOY, E_TOY)
    assert logits.shape == (3, 5)
    np.testing.assert_array_equal(logits, A1_LOGITS)


def test_every_position_predicts_answer():
    p = softmax(lm_logits(H_TOY, E_TOY))
    # 세 위치 모두 가장 높은 token이 학습 문장의 다음 token이다
    assert [VOCAB[i] for i in p.argmax(-1)] == list(ANSWERS)
    assert len(INPUTS) == len(ANSWERS) == 3
    # 그 확률 0.624, 0.905, 0.848(글의 표)
    np.testing.assert_allclose(p.max(-1), [0.624, 0.905, 0.848], atol=5e-4)


def test_generation_uses_last_row():
    # 생성에 쓰는 것은 마지막 행 하나이고, 1번에서 따로 계산한 logits와 같다
    np.testing.assert_array_equal(lm_logits(H_TOY, E_TOY)[-1], lm_logits(H_TOY[-1], E_TOY))


def test_classification_head():
    z = W_CLS @ H_TOY[-1]
    # 같은 hidden state에 다른 행렬 [2, 4]: logits (2, -2), 확률 0.982 / 0.018
    np.testing.assert_array_equal(z, [2, -2])
    np.testing.assert_allclose(softmax(z), [0.982, 0.018], atol=5e-4)
    # parameter 수: LM head 4 x 5 = 20, 분류 head 4 x 2 = 8
    assert (E_TOY.size, W_CLS.size) == (20, 8)


def test_real_head_sizes():
    # GPT-2: 768 x 50,257 = 38,597,376, 모델 124,439,808개 중 31.0%
    assert (GPT2_HEAD.head, f"{GPT2_HEAD.share:.1%}") == (38_597_376, "31.0%")
    # Qwen2.5-0.5B: 896 x 151,936 = 136,134,656, 27.6%
    assert (QWEN25_05B_HEAD.head, f"{QWEN25_05B_HEAD.share:.1%}") == (136_134_656, "27.6%")


def test_logits_memory():
    # GPT-2, prompt 1,000 token: 모든 위치 201.0 MB, 마지막 하나 0.20 MB(float32)
    assert round(logits_bytes(1_000, GPT2_HEAD.vocab) / 1e6, 1) == 201.0
    assert round(logits_bytes(1, GPT2_HEAD.vocab) / 1e6, 2) == 0.20
    # Qwen2.5-0.5B: 607.7 MB 대 0.61 MB
    assert round(logits_bytes(1_000, QWEN25_05B_HEAD.vocab) / 1e6, 1) == 607.7


def test_matches_torch_linear():
    head = torch.nn.Linear(4, 5, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.tensor(E_TOY))  # nn.Linear의 weight도 [out, in] = [vocab, hidden]
    out = head(torch.tensor(H_TOY, dtype=torch.float32))
    # numpy 내적과 nn.Linear가 같고, softmax도 torch와 같다
    np.testing.assert_allclose(out.detach().numpy(), lm_logits(H_TOY, E_TOY), atol=1e-6)
    np.testing.assert_allclose(
        torch.softmax(out, -1).detach().numpy(), softmax(lm_logits(H_TOY, E_TOY)), atol=1e-6
    )
