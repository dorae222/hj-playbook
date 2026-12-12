"""실제 Qwen3-0.6B에서 RoPE 직전과 직후의 Query·Key를 꺼낸다.

RoPE 직후의 값은 ../real_model.py의 capture_attention이 꺼낸다(attention 함수의 입력).
RoPE 직전의 값은 q_norm, k_norm의 출력에 forward hook을 걸어 꺼낸다.
실제: Qwen3Attention.forward의 q_norm(L245)과 apply_rotary_pos_emb 호출(L250)
  https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L245
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np

QWEN3_ROPE_THETA = 1_000_000.0  # Qwen3-0.6B config.json의 rope_theta
QWEN3_HEAD_DIM = 128  # Qwen3-0.6B config.json의 head_dim


@contextmanager
def capture_pre_rope(model) -> Iterator[dict[int, dict[str, np.ndarray]]]:
    """layer마다 RoPE 직전의 q [heads, T, head_dim]와 k [kv_heads, T, head_dim]를 기록한다(batch 0번).

    q_norm의 출력 모양은 [B, T, heads, head_dim]이라 축을 바꿔 capture_attention의 query와 맞춘다.
    """
    records: dict[int, dict[str, np.ndarray]] = {}
    handles = []
    for idx, layer in enumerate(model.model.layers):
        for name, norm in (("q", layer.self_attn.q_norm), ("k", layer.self_attn.k_norm)):

            def hook(_mod, _inp, out, idx=idx, name=name):
                arr = out[0].detach().float().numpy().transpose(1, 0, 2)
                records.setdefault(idx, {})[name] = arr

            handles.append(norm.register_forward_hook(hook))
    try:
        yield records
    finally:
        for h in handles:
            h.remove()


def hf_cos_sin(model, length: int) -> tuple[np.ndarray, np.ndarray]:
    """Hugging Face Qwen3RotaryEmbedding이 위치 0..length-1에 만드는 cos, sin. 둘 다 [length, head_dim]."""
    import torch

    pos = torch.arange(length)[None]
    x = torch.zeros(1, dtype=torch.float32)  # dtype과 device만 알려 주는 자리표시
    with torch.no_grad():
        cos, sin = model.model.rotary_emb(x, pos)
    return cos[0].numpy(), sin[0].numpy()
