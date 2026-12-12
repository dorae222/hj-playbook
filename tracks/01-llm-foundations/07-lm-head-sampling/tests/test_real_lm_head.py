"""Qwen3-0.6B의 LM head(tied)와 generation_config를 실제 파일과 Hugging Face 출력으로 지킨다."""

import numpy as np
import pytest
import torch
from lm_head import QWEN3_HEAD
from real_lm_head import (
    SENTENCE,
    generation_setting,
    hf_warp,
    numpy_logits,
    run_with_norm_input,
    top_tokens,
)
from sampling import Setting, kept, shape


@pytest.fixture(scope="module")
def qwen3_run(qwen3_dir, qwen3_model):
    import real_model

    tok = real_model.load_hf_tokenizer(qwen3_dir)
    ids = tok(SENTENCE, return_tensors="pt").input_ids
    x, logits = run_with_norm_input(qwen3_model, ids)
    return {"tok": tok, "ids": ids, "x": x, "logits": logits}


def test_tied_head(qwen3_dir, qwen3_model):
    import real_model

    # config는 tie_word_embeddings true이고, 모델 안에서 두 weight가 같은 메모리를 쓴다
    assert real_model.load_config(qwen3_dir)["tie_word_embeddings"] is True
    assert qwen3_model.lm_head.weight.data_ptr() == qwen3_model.model.embed_tokens.weight.data_ptr()
    # 파일에는 lm_head.weight가 따로 들어 있지만 값은 embed_tokens와 똑같다
    head = real_model.load_tensor(qwen3_dir, "lm_head.weight")
    assert np.array_equal(head, real_model.load_tensor(qwen3_dir, "model.embed_tokens.weight"))


def test_head_size(qwen3_model):
    # 1,024 x 151,936 = 155,582,464개, 모델 596,049,920개의 26.1%(parameters()는 tied를 한 번 센다)
    assert QWEN3_HEAD.head == qwen3_model.lm_head.weight.numel() == 155_582_464
    assert QWEN3_HEAD.total == sum(p.numel() for p in qwen3_model.parameters())
    assert f"{QWEN3_HEAD.share:.1%}" == "26.1%"


def test_numpy_head_matches(qwen3_dir, qwen3_run):
    import real_model

    norm_w = real_model.load_tensor(qwen3_dir, "model.norm.weight").astype(np.float64)
    embed = real_model.load_tensor(qwen3_dir, "model.embed_tokens.weight").astype(np.float64)
    ours, hf = numpy_logits(qwen3_run["x"], norm_w, embed), qwen3_run["logits"]
    # final norm + embed_tokens의 전치 = HF logits [4, 151936](float32 차이 1e-4 안, 최대 logit 약 19)
    assert ours.shape == hf.shape == (4, 151_936)
    np.testing.assert_allclose(ours, hf, atol=1e-4)


def test_logits_to_keep(qwen3_model, qwen3_run):
    with torch.no_grad():
        last = qwen3_model(qwen3_run["ids"], logits_to_keep=1).logits
    # logits_to_keep=1이면 [1, 1, vocab]만 만들고, 값은 모든 위치를 만든 것의 마지막 행과 같다
    assert tuple(last.shape) == (1, 1, 151_936)
    np.testing.assert_allclose(last[0, 0].double().numpy(), qwen3_run["logits"][-1], atol=1e-4)


def test_next_token(qwen3_run):
    top = top_tokens(qwen3_run["logits"][-1], qwen3_run["tok"], 2)
    # "The cat sat down" 다음 token: " on" 0.373, " and" 0.183
    assert [t for t, _, _ in top] == [" on", " and"]
    np.testing.assert_allclose([p for _, _, p in top], [0.373, 0.183], atol=5e-4)


def test_generation_config_kept(qwen3_dir, qwen3_run):
    z = qwen3_run["logits"][-1]
    gen = generation_setting(qwen3_dir)
    # Qwen3-0.6B의 generation_config: T 0.6, top-k 20, top-p 0.95
    assert gen == Setting(0.6, 20, 0.95)
    # 이 문맥에서는 T 0.6이 분포를 뾰족하게 해 top-p가 4개만 남긴다
    assert kept(shape(z, gen)) == 4
    # T 1에서 top-p 0.95만 걸면 39개, top-k 20 뒤에 걸면(다시 정규화) 10개
    assert kept(shape(z, Setting(1.0, top_p=0.95))) == 39
    assert kept(shape(z, Setting(1.0, 20, 0.95))) == 10
    # numpy shape와 HF warper가 실제 분포에서도 같다
    np.testing.assert_allclose(shape(z, gen), hf_warp(z, gen), atol=1e-12)
