"""실제 모델의 attention이 손으로 짠 numpy 식과 같은지, 글의 GPT-2 숫자를 지킨다."""

import numpy as np
import pytest
import torch
from attention import attention, causal_mask

SENTENCE, CHANGED = "The cat sat down", "The cat sat up"  # 글의 문장. 마지막 token만 다르다
KV_GROUP = 2  # Qwen3-0.6B: Query head 16개가 Key·Value head 8개를 둘씩 같이 쓴다


@pytest.fixture(scope="module")
def qwen3_run(qwen3_dir, qwen3_model):
    import real_model

    tok = real_model.load_hf_tokenizer(qwen3_dir)
    ids = tok(SENTENCE, return_tensors="pt").input_ids
    with real_model.capture_attention() as records, torch.no_grad():
        qwen3_model(ids)
    return records


@pytest.mark.parametrize("layer, head", [(0, 0), (0, 15), (27, 7)])
def test_qwen3_head_matches_numpy(qwen3_run, layer, head):
    r = qwen3_run[layer]
    kv = head // KV_GROUP
    t = r["query"].shape[1]
    out, w = attention(r["query"][head], r["key"][kv], r["value"][kv], causal_mask(t))
    # 같은 q, k, v로 손계산한 weight와 출력이 Hugging Face eager 구현과 float32 오차 안에서 같다
    np.testing.assert_allclose(w, r["weights"][head], atol=1e-5)
    np.testing.assert_allclose(out, r["output"][:, head], atol=1e-5)


def test_qwen3_upper_triangle_is_zero(qwen3_run):
    t = qwen3_run[0]["weights"].shape[-1]
    upper = causal_mask(t)
    # 28 layer × 16 head 어디에서도 뒤 token에 주는 weight는 정확히 0
    assert len(qwen3_run) == 28
    assert max(float(np.abs(r["weights"][:, upper]).max()) for r in qwen3_run.values()) == 0.0


def test_gpt2_numbers_from_post(gpt2_dir):
    from transformers import AutoTokenizer, GPT2Model

    tok = AutoTokenizer.from_pretrained(gpt2_dir)
    model = GPT2Model.from_pretrained(gpt2_dir, attn_implementation="eager").eval()
    a, b = (tok(s, return_tensors="pt").input_ids for s in (SENTENCE, CHANGED))
    # 글: token id [464, 3797, 3332, 866]
    assert a[0].tolist() == [464, 3797, 3332, 866]
    with torch.no_grad():
        oa, ob = model(a, output_attentions=True), model(b)
    # 글: layer 0, head 0의 attention weight 표
    expected = [
        [1, 0, 0, 0],
        [0.7043, 0.2957, 0, 0],
        [0.6043, 0.1052, 0.2905, 0],
        [0.3641, 0.3628, 0.1952, 0.0778],
    ]
    np.testing.assert_allclose(oa.attentions[0][0, 0].numpy(), expected, atol=5e-5)
    # 글: 마지막 token만 바꾸면 앞 세 token의 마지막 layer 출력은 정확히 같고, 마지막은 8.74만큼 다르다
    diff = (oa.last_hidden_state[0] - ob.last_hidden_state[0]).abs().max(-1).values
    assert diff[:3].tolist() == [0.0, 0.0, 0.0]
    assert diff[3].item() == pytest.approx(8.736938, abs=1e-3)
