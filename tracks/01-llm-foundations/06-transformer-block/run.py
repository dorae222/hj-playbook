"""lesson 06 실행: RMSNorm과 SwiGLU의 예제 표, QK-Norm 표를 찍고, 실제 Qwen3 layer를 numpy로 다시 계산한다.

python run.py                           # 글의 예제
python run.py --shift 10 --scale 4      # x에 더하는 값, W_Q·W_K의 배율을 바꾼다
python run.py --gain 1.189              # QK-Norm의 gain(none 열에는 걸지 않는다)
python run.py --model qwen3 --layer 13  # 실제 layer 하나
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # track 폴더의 real_model

import real_model  # noqa: E402
from block import X_TOY, layer_norm, rms_norm, toy_block  # noqa: E402
from qk_norm import K_TOY, Q_LAST, head2_attention  # noqa: E402
from real_block import block_params, capture_layer_io, decoder_layer, load_layer  # noqa: E402

SCALES = (0.5, 1.0, 2.0)  # 글의 표에서 고른 W_Q, W_K 배율


def fmt(v: np.ndarray) -> str:
    """벡터를 (a, b, c, d) 꼴로, 소수 셋째 자리까지."""
    return "(" + ", ".join(f"{x:.3f}" for x in v) + ")"


def show_norms(shift: float) -> None:
    """x, x + shift, 3x에 LayerNorm과 RMSNorm을 걸어 비교한다."""
    print("== 1. LayerNorm과 RMSNorm ==")
    for name, x in (("x", X_TOY), (f"x + {shift:g}", X_TOY + shift), ("x × 3", 3 * X_TOY)):
        print(f"{name:<10} LayerNorm {fmt(layer_norm(x))}  RMSNorm {fmt(rms_norm(x))}")


def show_ffn() -> None:
    """글의 block 한 번: h, FFN 입력, gate와 up, 출력."""
    r = toy_block()
    print("\n== 2. SwiGLU FFN ==")
    print(f"h = x + attention {fmt(r['h'])}, u = RMSNorm(h) {fmt(r['u'])}")
    print(f"gate g {fmt(r['g'])}  up v {fmt(r['v'])}  SiLU(g)×v {fmt(r['p'])}")
    print(f"FFN 출력 {fmt(r['out'])}  block 출력 {fmt(r['block_out'])}")


def show_qk(scale: float, gain: float) -> None:
    """W_Q, W_K 배율에 따라 '사과를'의 score와 weight를 정규화 범위별로 찍는다.

    none: 정규화 없음, all: OLMo 2처럼 4칸 전체, head: Qwen3처럼 head 2의 두 칸만.
    """
    print(f"\n== 3. QK-Norm (head 2, '사과를', gain {gain:g}) ==")
    print("   c |  none score  weight |  all score  weight | head score  weight")
    for c in sorted({*SCALES, scale}):
        cells = []
        for n in ("none", "all", "head"):
            s, w = head2_attention(
                Q_LAST, K_TOY, scale=c, norm=n, gain=1.0 if n == "none" else gain
            )
            cells.append(f"{s[2]:9.3f} {w[2]:7.4f}")
        print(f"{c:4g} | " + " | ".join(cells))


def show_real(layer: int) -> None:
    """Qwen3 layer 하나를 numpy로 다시 계산해 Hugging Face와 비교한다."""
    import torch

    folder = real_model.find_local(real_model.QWEN3)
    if folder is None:
        print("Qwen3-0.6B 파일이 없어 건너뜀: python ../real_model.py --download")
        return
    model = real_model.load_hf_model(folder)
    ids = real_model.load_hf_tokenizer(folder)("The cat sat down", return_tensors="pt").input_ids
    with capture_layer_io(model) as rec, torch.no_grad():
        model(ids)
    r, ours = rec[layer], decoder_layer(rec[layer]["x"], load_layer(folder, layer))
    print(f"\n== Qwen3 layer {layer}: parameter {block_params()['total']:,}개 ==")
    print(f"residual 가장 큰 값 {np.abs(r['out']).max():.1f}")
    for key in ("h", "out"):
        print(f"{key:>3} 차이 {np.abs(ours[key] - r[key]).max():.2e}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shift", type=float, default=1.0, help="x에 더하는 값")
    parser.add_argument("--scale", type=float, default=1.5, help="W_Q, W_K 배율")
    parser.add_argument("--gain", type=float, default=1.0, help="QK-Norm의 gain")
    parser.add_argument("--model", choices=["qwen3"], help="실제 모델로 확인")
    parser.add_argument("--layer", type=int, default=0)
    args = parser.parse_args()
    show_norms(args.shift)
    show_ffn()
    show_qk(args.scale, args.gain)
    if args.model:
        show_real(args.layer)


if __name__ == "__main__":
    main()
