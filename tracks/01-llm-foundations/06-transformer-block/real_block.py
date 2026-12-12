"""Qwen3-0.6B decoder layer 하나를 실제 weight로 numpy에서 다시 계산한다.

순서(Qwen3DecoderLayer.forward, L298~L316):
    a = RMSNorm(x)                              input_layernorm, [T, 1024]
    q, k, v = a W_Q, a W_K, a W_V               [T, 16, 128], [T, 8, 128], [T, 8, 128]
    q, k = RMSNorm_head(q), RMSNorm_head(k)     q_norm, k_norm: head마다 128칸(QK-Norm)
    q, k = RoPE(q), RoPE(k)                     lesson 04의 rope_half
    o = GQA(q, k, v) W_O                        lesson 05의 gqa, [T, 1024]
    h = x + o                                   첫 residual
    out = h + SwiGLU(RMSNorm(h))                post_attention_layernorm, mlp

실제: https://github.com/huggingface/transformers/blob/aa0bd039d28e0bed2d1c57a5cca6b7c2531885f3/src/transformers/models/qwen3/modeling_qwen3.py#L276
줄인 것: batch 1, cache 없음, float64로 계산한다(Hugging Face는 float32라 1e-4 안에서 같다).
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TRACK_DIR = Path(__file__).resolve().parent.parent
for _lesson in ("04-position-rope", "05-multi-head-gqa"):  # 앞 lesson의 함수를 그대로 쓴다
    if str(TRACK_DIR / _lesson) not in sys.path:
        sys.path.append(str(TRACK_DIR / _lesson))

from block import rms_norm, swiglu  # noqa: E402
from mha import gqa  # noqa: E402
from rope import inv_freq, rope_half  # noqa: E402


@dataclass(frozen=True)
class BlockShape:
    """decoder layer의 모양. 기본값은 Qwen3-0.6B config.json의 값이다."""

    hidden: int = 1024  # hidden_size
    heads: int = 16  # num_attention_heads
    kv_heads: int = 8  # num_key_value_heads
    head_dim: int = 128  # head_dim(hidden / heads가 아니다: 16 × 128 = 2048)
    inter: int = 3072  # intermediate_size(SwiGLU의 너비, hidden의 3배)
    eps: float = 1e-6  # rms_norm_eps
    rope_theta: float = 1_000_000.0  # rope_theta


QWEN3_BLOCK = BlockShape()
QWEN3_VOCAB = 151_936  # config.json의 vocab_size
QWEN3_LAYERS = 28  # num_hidden_layers

# safetensors 안의 이름(model.layers.{i}. 뒤)과 LayerWeights 필드
WEIGHT_NAMES = {
    "input_norm": "input_layernorm.weight",
    "q_proj": "self_attn.q_proj.weight",
    "k_proj": "self_attn.k_proj.weight",
    "v_proj": "self_attn.v_proj.weight",
    "o_proj": "self_attn.o_proj.weight",
    "q_norm": "self_attn.q_norm.weight",
    "k_norm": "self_attn.k_norm.weight",
    "post_norm": "post_attention_layernorm.weight",
    "gate": "mlp.gate_proj.weight",
    "up": "mlp.up_proj.weight",
    "down": "mlp.down_proj.weight",
}


@dataclass(frozen=True)
class LayerWeights:
    """layer 하나의 weight. 행렬은 nn.Linear처럼 [출력, 입력] 모양이다."""

    input_norm: np.ndarray  # [1024]
    q_proj: np.ndarray  # [2048, 1024]
    k_proj: np.ndarray  # [1024, 1024]
    v_proj: np.ndarray  # [1024, 1024]
    o_proj: np.ndarray  # [1024, 2048]
    q_norm: np.ndarray  # [128]: 모든 head가 같은 gain을 쓴다
    k_norm: np.ndarray  # [128]
    post_norm: np.ndarray  # [1024]
    gate: np.ndarray  # [3072, 1024]
    up: np.ndarray  # [3072, 1024]
    down: np.ndarray  # [1024, 3072]


def load_layer(folder: Path, layer: int) -> LayerWeights:
    """model.safetensors에서 layer 하나의 weight 11개를 float64로 꺼낸다."""
    import real_model

    tensors = {
        field: real_model.load_tensor(folder, f"model.layers.{layer}.{name}").astype(np.float64)
        for field, name in WEIGHT_NAMES.items()
    }
    return LayerWeights(**tensors)


def attention_part(x: np.ndarray, w: LayerWeights, s: BlockShape) -> np.ndarray:
    """x [T, hidden] -> o_proj 뒤의 attention 출력 [T, hidden]. causal, 위치는 0부터."""
    t = x.shape[0]
    a = rms_norm(x, w.input_norm, s.eps)
    q = (a @ w.q_proj.T).reshape(t, s.heads, s.head_dim)
    k = (a @ w.k_proj.T).reshape(t, s.kv_heads, s.head_dim)
    v = (a @ w.v_proj.T).reshape(t, s.kv_heads, s.head_dim)
    # QK-Norm: head로 나눈 뒤 head마다 128칸에 RMSNorm(OLMo 2는 나누기 전 전체에 건다)
    q, k = rms_norm(q, w.q_norm, s.eps), rms_norm(k, w.k_norm, s.eps)
    pos, theta = np.arange(t), inv_freq(s.head_dim, s.rope_theta)
    q = rope_half(q.transpose(1, 0, 2), pos, theta)  # [heads, T, head_dim]
    k = rope_half(k.transpose(1, 0, 2), pos, theta)
    out, _ = gqa(q, k, v.transpose(1, 0, 2))  # [T, heads, head_dim]
    return out.reshape(t, s.heads * s.head_dim) @ w.o_proj.T


def decoder_layer(x: np.ndarray, w: LayerWeights, s: BlockShape = QWEN3_BLOCK) -> dict:
    """pre-norm block 한 번. 첫 residual 뒤 h와 layer 출력 out을 돌려준다(둘 다 [T, hidden])."""
    h = x + attention_part(x, w, s)
    ffn = swiglu(rms_norm(h, w.post_norm, s.eps), w.gate, w.up, w.down)
    return {"h": h, "out": h + ffn["out"]}


def block_params(s: BlockShape = QWEN3_BLOCK) -> dict[str, int]:
    """layer 하나의 parameter 수를 부품별로 센다(bias 없음)."""
    q_out, kv_out = s.heads * s.head_dim, s.kv_heads * s.head_dim
    attention = 2 * s.hidden * q_out + 2 * s.hidden * kv_out  # q, o와 k, v
    mlp = 3 * s.hidden * s.inter
    norms = 2 * s.hidden + 2 * s.head_dim  # input, post_attention + q_norm, k_norm
    return {"attention": attention, "mlp": mlp, "norms": norms, "total": attention + mlp + norms}


def model_params(
    s: BlockShape = QWEN3_BLOCK, vocab: int = QWEN3_VOCAB, layers: int = QWEN3_LAYERS
) -> int:
    """embedding + layer들 + 마지막 norm. Qwen3-0.6B는 lm_head가 embedding을 같이 쓴다(tied)."""
    return vocab * s.hidden + layers * block_params(s)["total"] + s.hidden


@contextmanager
def capture_layer_io(model) -> Iterator[dict[int, dict[str, np.ndarray]]]:
    """layer마다 입력 x, 첫 residual 뒤 h, 출력 out을 기록한다(batch 0번, [T, hidden]).

    h는 post_attention_layernorm에 들어가는 값이라 그 모듈의 forward pre-hook으로 꺼낸다.
    """
    rec: dict[int, dict[str, np.ndarray]] = {}
    handles = []
    for i, layer in enumerate(model.model.layers):
        slot = rec.setdefault(i, {})

        def on_layer(_m, args, kwargs, out, slot=slot):
            x = args[0] if args else kwargs["hidden_states"]
            slot["x"] = x[0].detach().double().numpy()
            slot["out"] = (out[0] if isinstance(out, tuple) else out)[0].detach().double().numpy()

        def on_norm(_m, args, slot=slot):
            slot["h"] = args[0][0].detach().double().numpy()

        handles.append(layer.register_forward_hook(on_layer, with_kwargs=True))
        handles.append(layer.post_attention_layernorm.register_forward_pre_hook(on_norm))
    try:
        yield rec
    finally:
        for handle in handles:
            handle.remove()
