"""실제 모델에서 attention 블록의 출력과 KV cache의 byte를 꺼낸다.

- self_attn의 출력(o_proj 뒤)은 forward hook으로 꺼낸다. o_proj 앞의 head별 출력은 ../real_model.py의 capture_attention이 꺼낸다.
- cache는 모델을 use_cache=True로 한 번 돌리고 layer마다 keys, values의 byte를 더한다.
실제: Qwen3Attention.forward의 reshape과 o_proj(L271~L272)
  https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L271
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np


@contextmanager
def capture_attn_block(model) -> Iterator[dict[int, np.ndarray]]:
    """layer마다 self_attn 블록의 출력 [T, hidden]을 기록한다(batch 0번, o_proj 뒤)."""
    records: dict[int, np.ndarray] = {}
    handles = []
    for idx, layer in enumerate(model.model.layers):

        def hook(_mod, _inp, out, idx=idx):
            records[idx] = out[0][0].detach().float().numpy()

        handles.append(layer.self_attn.register_forward_hook(hook))
    try:
        yield records
    finally:
        for h in handles:
            h.remove()


def cache_report(model, ids) -> tuple[int, tuple[int, ...]]:
    """use_cache=True로 한 번 돌린 뒤 (모든 layer의 Key·Value byte 합, layer 0 Key의 모양)."""
    import torch

    with torch.no_grad():
        out = model(ids, use_cache=True)
    # DynamicCache: layer마다 keys, values [B, KV head, T, head_dim]
    layers = out.cache.layers
    total = sum(t.numel() * t.element_size() for lay in layers for t in (lay.keys, lay.values))
    return total, tuple(layers[0].keys.shape)
