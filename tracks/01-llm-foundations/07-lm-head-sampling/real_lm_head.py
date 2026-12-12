"""Qwen3-0.6B의 LM head를 실제 weight로 다시 계산하고, 실제 분포에 sampling 설정을 걸어 본다.

1. 마지막 layer 출력 -> final norm(model.norm) -> embed_tokens의 전치를 곱한다(tied).
   Hugging Face의 logits와 같은지 본다.
2. generation_config.json의 설정(T 0.6, top-k 20, top-p 0.95)을 "The cat sat down" 다음
   token의 분포에 걸어 몇 개가 남는지 센다. sampling.shape와 HF warper가 같은지도 본다.

실제(final norm): https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L417
실제(lm_head, logits_to_keep): https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L443
줄인 것: batch 1, float64로 다시 계산한다(Hugging Face는 float32라 1e-4 안에서 같다).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

TRACK_DIR = Path(__file__).resolve().parent.parent
if str(TRACK_DIR / "06-transformer-block") not in sys.path:  # lesson 06의 rms_norm을 그대로 쓴다
    sys.path.append(str(TRACK_DIR / "06-transformer-block"))

from block import rms_norm  # noqa: E402
from sampling import Setting, softmax  # noqa: E402

SENTENCE = "The cat sat down"  # lesson 03~06과 같은 문장
QWEN3_EPS = 1e-6  # config.json의 rms_norm_eps


def run_with_norm_input(model, ids) -> tuple[np.ndarray, np.ndarray]:
    """모델을 한 번 돌려 (final norm의 입력 [T, d], HF logits [T, vocab])를 float64로 돌려준다.

    왜 hook인가: final norm 앞의 값은 outputs에 없다. pre-hook으로 model.norm의 입력을 꺼낸다.
    """
    import torch

    seen: dict[str, np.ndarray] = {}

    def grab(_module, args):
        seen["x"] = args[0][0].detach().double().numpy()

    handle = model.model.norm.register_forward_pre_hook(grab)
    try:
        with torch.no_grad():
            logits = model(ids).logits[0].double().numpy()
    finally:
        handle.remove()
    return seen["x"], logits


def numpy_logits(x: np.ndarray, norm_weight: np.ndarray, embed: np.ndarray) -> np.ndarray:
    """final norm과 LM head를 numpy로: RMSNorm(x) [T, d] @ embed.T [d, vocab] -> [T, vocab].

    tied이므로 LM head weight 자리에 embed_tokens [vocab, d]를 그대로 쓴다.
    """
    return rms_norm(x, norm_weight, QWEN3_EPS) @ embed.T


def generation_setting(folder: Path) -> Setting:
    """모델 폴더의 generation_config.json에서 sampling 설정을 읽는다."""
    cfg = json.loads((folder / "generation_config.json").read_text())
    return Setting(cfg["temperature"], cfg["top_k"], cfg["top_p"])


def hf_warp(logits: np.ndarray, s: Setting) -> np.ndarray:
    """Hugging Face의 warper 세 개를 generate()와 같은 순서로 걸고 softmax한 확률."""
    import torch
    from transformers.generation.logits_process import (
        LogitsProcessorList,
        TemperatureLogitsWarper,
        TopKLogitsWarper,
        TopPLogitsWarper,
    )

    warpers = LogitsProcessorList([TemperatureLogitsWarper(s.temperature)])
    if s.top_k is not None:
        warpers.append(TopKLogitsWarper(s.top_k))
    if s.top_p is not None:
        warpers.append(TopPLogitsWarper(s.top_p))
    scores = warpers(None, torch.tensor(logits, dtype=torch.float64)[None])
    return torch.softmax(scores, dim=-1)[0].numpy()


def top_tokens(logits: np.ndarray, tokenizer, n: int = 5) -> list[tuple[str, float, float]]:
    """확률이 큰 token n개의 (문자열, logit, 확률)."""
    p = softmax(logits)
    order = np.argsort(-logits)[:n]
    return [(tokenizer.decode([int(i)]), float(logits[i]), float(p[i])) for i in order]
