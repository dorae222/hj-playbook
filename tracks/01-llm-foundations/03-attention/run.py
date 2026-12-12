"""lesson 03 실행: 장난감 attention의 weight 표를 찍고, 실제 Qwen3 head 하나를 numpy로 다시 계산한다.

python run.py                         # 글의 예제: mask 없음과 causal mask
python run.py --swap peel --fill -10  # '먹고'를 '깎고'로, mask에 -inf 대신 -10
python run.py --model qwen3 --layer 0 --head 0 --text "The cat sat down"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # track 폴더의 real_model

import real_model  # noqa: E402
from attention import PEEL, PIZZA, TOKENS, X, attention, causal_mask, project, replace_row  # noqa: E402

SWAPS = {
    "pizza": (1, PIZZA, "피자를"),
    "peel": (2, PEEL, "깎고"),
}  # 글의 두 바꾸기: (자리, 입력, 이름)
KV_GROUP = 2  # Qwen3-0.6B: Query head 2개가 Key·Value head 하나를 같이 쓴다(lesson 05)


def print_table(title: str, names: list[str], w: np.ndarray) -> None:
    """행 = Query, 열 = Key인 표를 찍는다."""
    print(title)
    print(" " * 8 + "".join(f"{n[:7]:>9}" for n in names))
    for n, row in zip(names, w, strict=True):
        print(f"{n[:7]:>8}" + "".join(f"{v:9.4f}" for v in row))


def show_toy(swap: str | None, fill: float) -> None:
    """mask 없음과 causal mask의 weight 표, 마지막 출력."""
    x, names = X, list(TOKENS)
    if swap:
        pos, row, name = SWAPS[swap]
        x, names[pos] = replace_row(X, pos, row), name
    q, k, v = project(x)
    for mask, label in [
        (None, "mask 없음"),
        (causal_mask(len(x)), f"causal mask(가린 칸에 {fill} 더함)"),
    ]:
        out, w = attention(q, k, v, mask, fill)
        print_table(f"== {label}: attention weight ==", names, w)
        print("출력:\n", np.round(out, 4))


def show_real(text: str, layer: int, head: int) -> None:
    """Qwen3의 한 head를 가로챈 q, k, v로 다시 계산해 Hugging Face 값과 비교한다."""
    import torch

    folder = real_model.find_local(real_model.QWEN3)
    if folder is None:
        print("Qwen3-0.6B 파일이 없다: python ../real_model.py --download")
        return
    tok, model = real_model.load_hf_tokenizer(folder), real_model.load_hf_model(folder)
    ids = tok(text, return_tensors="pt").input_ids
    with real_model.capture_attention() as records, torch.no_grad():
        model(ids)
    r, kv = records[layer], head // KV_GROUP
    out, w = attention(r["query"][head], r["key"][kv], r["value"][kv], causal_mask(ids.shape[1]))
    names = [t.replace("Ġ", "␣") for t in tok.convert_ids_to_tokens(ids[0])]
    print_table(f"== Qwen3 layer {layer}, head {head}(KV head {kv}) ==", names, w)
    print("Hugging Face와 차이 최댓값: weight", np.abs(w - r["weights"][head]).max(),
          "/ 출력", np.abs(out - r["output"][:, head]).max())  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--swap", choices=sorted(SWAPS), help="한 token의 입력을 글의 다른 단어로")
    parser.add_argument("--fill", type=float, default=-np.inf, help="가린 칸의 score에 더할 값")
    parser.add_argument("--model", choices=["qwen3"], help="실제 모델로 확인")
    parser.add_argument("--text", default="The cat sat down")
    parser.add_argument("--layer", type=int, default=0, help="0~27")
    parser.add_argument("--head", type=int, default=0, help="0~15")
    args = parser.parse_args()
    if args.model:
        show_real(args.text, args.layer, args.head)
    else:
        show_toy(args.swap, args.fill)


if __name__ == "__main__":
    main()
