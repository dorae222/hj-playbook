"""lesson 05 실행: head 수를 바꿔 weight를 보고, KV cache 크기 표를 찍고, 실제 Qwen3의 GQA를 numpy로 다시 계산한다.

python run.py                                 # 글의 예제: head 1개와 2개, Qwen2.5-7B와 Qwen3-0.6B의 cache
python run.py --heads 4 --kv-heads 2 --length 131072
python run.py --model qwen3 --layer 13
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # track 폴더의 real_model

import real_model  # noqa: E402
from kv_cache import GB, QWEN3_06B, QWEN25_7B  # noqa: E402
from mha import K_TOY, Q_LAST, TOKENS, V_TOY, W_O, multi_head  # noqa: E402
from real_gqa import capture_attn_block  # noqa: E402

LENGTHS = (1024, 4096, 32768)  # 글의 길이 표에서 고른 값


def show_heads(n_heads: int) -> None:
    """'먹었다'의 Query로 head 1개와 n_heads개의 weight와 출력을 비교한다."""
    for h in sorted({1, 2, n_heads}):
        concat, weights = multi_head(Q_LAST, K_TOY, V_TOY, h)
        print(f"== head {h}개 (d_head = {4 // h}) ==")
        for j, w in enumerate(weights):
            print(f"  head {j + 1} weight", dict(zip(TOKENS, np.round(w, 3).tolist(), strict=True)))
        print("  이어 붙인 값", np.round(concat, 3), " W_O 뒤", np.round(concat @ W_O, 3))


def show_cache(kv_heads: int, length: int) -> None:
    """Qwen2.5-7B, Qwen3-0.6B, KV head 수를 바꾼 Qwen3-0.6B의 cache 크기."""
    custom = replace(QWEN3_06B, kv_heads=kv_heads)
    rows = [
        ("Qwen2.5-7B(KV 4)", QWEN25_7B),
        ("Qwen3-0.6B(KV 8)", QWEN3_06B),
        (f"Qwen3-0.6B(KV {kv_heads})", custom),
    ]
    lengths = sorted({*LENGTHS, length})
    print("\n== KV cache, BF16 ==")
    print(f"{'모델':<20}{'token당 byte':>14}" + "".join(f"{n:>12,}" for n in lengths))
    for name, shape in rows:
        print(
            f"{name:<20}{shape.bytes_per_token():>14,}"
            + "".join(f"{shape.cache_bytes(n) / GB:>11.3f}G" for n in lengths)
        )


def show_real(layer: int) -> None:
    """Qwen3 한 layer: 가로챈 q, k, v로 GQA와 o_proj를 numpy로 계산해 Hugging Face와 비교한다."""
    import torch
    from mha import gqa

    folder = real_model.find_local(real_model.QWEN3)
    if folder is None:
        print("Qwen3-0.6B 파일이 없다: python ../real_model.py --download")
        return
    tok, model = real_model.load_hf_tokenizer(folder), real_model.load_hf_model(folder)
    ids = tok("The cat sat down", return_tensors="pt").input_ids
    with real_model.capture_attention() as rec, capture_attn_block(model) as blk, torch.no_grad():
        model(ids)
    r = rec[layer]
    out, _ = gqa(r["query"], r["key"], r["value"])
    o_proj = model.model.layers[layer].self_attn.o_proj.weight.detach().numpy()
    print(f"\n== Qwen3 layer {layer}: q {r['query'].shape}, k {r['key'].shape} ==")
    print("head별 출력 차이:", np.abs(out - r["output"]).max())
    print("o_proj 뒤 차이:", np.abs(out.reshape(out.shape[0], -1) @ o_proj.T - blk[layer]).max())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--heads", type=int, default=2, choices=[1, 2, 4], help="장난감의 head 수")
    parser.add_argument(
        "--kv-heads", type=int, default=16, help="Qwen3-0.6B의 KV head 수를 바꿔 계산"
    )
    parser.add_argument("--length", type=int, default=40960, help="cache 표에 더할 길이")
    parser.add_argument("--model", choices=["qwen3"], help="실제 모델로 확인")
    parser.add_argument("--layer", type=int, default=0, help="0~27")
    args = parser.parse_args()
    show_heads(args.heads)
    show_cache(args.kv_heads, args.length)
    if args.model:
        show_real(args.layer)


if __name__ == "__main__":
    main()
