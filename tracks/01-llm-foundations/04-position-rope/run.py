"""lesson 04 실행: 위치 벡터, RoPE 점수, 길이 늘리기 표를 찍고, 실제 Qwen3의 RoPE를 numpy로 다시 계산한다.

python run.py                          # 글의 세 예제
python run.py --base 500000 --scale 8  # base와 늘리는 배율을 바꿔 본다
python run.py --model qwen3 --shift 1000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # track 폴더의 real_model

import real_model  # noqa: E402
from extend import Extension, ntk_base, pi_theta, ramp, wavelength, yarn_inv_temperature, yarn_theta  # noqa: E402
from real_rope import QWEN3_HEAD_DIM, QWEN3_ROPE_THETA, capture_pre_rope  # noqa: E402
from rope import (  # noqa: E402
    K_TOY,
    Q_TOY,
    SENT_A,
    SENT_B,
    inv_freq,
    rope_half,
    score,
    self_attention,
    sinusoidal,
    words,
)

DISTANCES = ((3, 2), (3, 1), (3, 0), (1003, 3))  # 글의 점수 표: (m, n), 거리 1, 2, 3, 1000


def show_order(base: float) -> None:
    """위치 벡터를 더하기 전과 뒤, 두 문장에서 bites의 attention weight."""
    print(f"== 1. 'bites'의 attention weight (sinusoidal base {base:g}) ==")
    for sent in (SENT_A, SENT_B):
        plain = self_attention(words(sent))[1][2]
        with_pe = self_attention(words(sent) + sinusoidal(np.arange(4), 4, base))[1][2]
        print(
            f"{' '.join(sent):<20} 위치 없음 {np.round(plain, 3)}  위치 더함 {np.round(with_pe, 3)}"
        )


def show_rope(base: float) -> None:
    """q와 k를 함께 옮길 때와 k만 옮길 때의 점수."""
    theta = inv_freq(4, base)
    print(f"\n== 2. RoPE 점수 (d = 4, θ = {np.round(theta, 6).tolist()}) ==")
    print("   s   함께 옮김   k만 옮김")
    for s in (0, 1, 2, 5, 10, 100, 1000):
        print(
            f"{s:>4}  {score(Q_TOY, K_TOY, 3 + s, 1 + s, theta):9.4f}  {score(Q_TOY, K_TOY, 3, 1 + s, theta):9.4f}"
        )


def show_extend(cfg: Extension) -> None:
    """RoPE, PI, YaRN의 각도와 거리별 점수."""
    theta = inv_freq(cfg.d, cfg.base)
    print(f"\n== 3. 길이 늘리기 (L = {cfg.train_len}, s = {cfg.scale:g}) ==")
    print(
        "파장(token)",
        np.round(wavelength(theta), 2),
        " γ",
        ramp(cfg),
        f" NTK base {ntk_base(cfg):,.0f}",
    )
    print("거리      RoPE        PI      YaRN")
    for m, n in DISTANCES:
        row = [score(Q_TOY, K_TOY, m, n, t) for t in (theta, pi_theta(cfg), yarn_theta(cfg))]
        print(f"{m - n:>4}" + "".join(f"{v:10.4f}" for v in row))
    print(
        f"√(1/t) = {yarn_inv_temperature(cfg.scale):.4f}, score에 곱하는 1/t = {yarn_inv_temperature(cfg.scale) ** 2:.4f}"
    )


def show_real(shift: int) -> None:
    """Qwen3 layer 0, head 0: 위치를 함께 옮겨도 점수가 같은지, 파장이 학습 길이보다 긴 쌍은 몇 개인지."""
    import torch

    folder = real_model.find_local(real_model.QWEN3)
    if folder is None:
        print("Qwen3-0.6B 파일이 없다: python ../real_model.py --download")
        return
    tok, model = real_model.load_hf_tokenizer(folder), real_model.load_hf_model(folder)
    ids = tok("The cat sat down", return_tensors="pt").input_ids
    with capture_pre_rope(model) as pre, torch.no_grad():
        model(ids)
    theta = inv_freq(QWEN3_HEAD_DIM, QWEN3_ROPE_THETA)
    q, k = pre[0]["q"][0, 3].astype(np.float64), pre[0]["k"][0, 1].astype(np.float64)
    print("\n== 4. Qwen3 layer 0, head 0의 실제 q, k ==")
    for m, n in ((3, 1), (3 + shift, 1 + shift), (3, 1 + shift)):
        print(f"q 위치 {m}, k 위치 {n}: 점수 {rope_half(q, m, theta) @ rope_half(k, n, theta):.4f}")
    long = int((wavelength(theta) > model.config.max_position_embeddings).sum())
    print(f"64쌍 가운데 파장이 {model.config.max_position_embeddings:,} token보다 긴 쌍: {long}개")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", type=float, default=10000.0, help="θ_i = base^(-2i/d)의 base")
    parser.add_argument("--scale", type=float, default=4.0, help="늘리는 배율 s = L'/L")
    parser.add_argument("--model", choices=["qwen3"], help="실제 모델로 확인")
    parser.add_argument(
        "--shift", type=int, default=1000, help="실제 모델에서 q, k를 함께 옮길 거리"
    )
    args = parser.parse_args()
    show_order(args.base)
    show_rope(args.base)
    show_extend(Extension(scale=args.scale, base=args.base))
    if args.model:
        show_real(args.shift)


if __name__ == "__main__":
    main()
