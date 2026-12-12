"""lesson 02 실행: 장난감 Embedding으로 행을 꺼내고, 실제 safetensors 파일에서 행을 손으로 읽는다.

python run.py                          # 글의 예제: 꺼내기, cosine, gradient
python run.py --ids 2 0 2 --lr 0.5     # 다른 입력과 학습률
python run.py --model qwen3 --token-id 151645   # 실제 파일에서 행 하나를 byte 위치로 읽기
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # track 폴더의 real_model

import real_model  # noqa: E402
from embedding import GRAD_OUT, TOKENS, TOY_E, cosine_matrix, embedding_grad, lookup  # noqa: E402
from safetensors_reader import read_header, read_rows  # noqa: E402

EMBED_NAME = {"qwen3": "model.embed_tokens.weight", "gpt2": "wte.weight"}  # 파일 안의 tensor 이름


def show_toy(ids: list[int], lr: float) -> None:
    """꺼낸 행, cosine 표, 한 step 뒤 바뀐 행을 찍는다. ids가 3개가 아니면 gradient를 1로 둔다."""
    np.set_printoptions(precision=3, suppress=True)
    print("입력 id", ids, "->", [TOKENS[i] for i in ids])
    print(lookup(TOY_E, ids))
    print("cosine(행: 강아지, 자동차, 고양이, 트럭)\n", cosine_matrix(TOY_E))
    grad_out = GRAD_OUT if len(ids) == len(GRAD_OUT) else np.ones((len(ids), 4), np.float32)
    grad = embedding_grad(ids, grad_out, len(TOKENS))
    print("gradient\n", grad)
    changed = [TOKENS[i] for i in np.flatnonzero(grad.any(axis=1))]
    print(f"lr {lr}로 한 step 뒤 바뀌는 행: {changed}")


def show_real(model: str, token_id: int) -> None:
    """실제 모델 파일의 header를 읽고 token_id의 행이 있는 byte 위치와 값 앞 4개를 찍는다."""
    folder = real_model.find_local({"qwen3": real_model.QWEN3, "gpt2": real_model.GPT2}[model])
    if folder is None:
        print("모델 파일이 없다: python ../real_model.py --download")
        return
    path = folder / "model.safetensors"
    n, meta, infos = read_header(path)
    info = infos[EMBED_NAME[model]]
    print(f"header 길이 N = {n:,} byte, tensor {len(infos)}개, metadata {meta}")
    print(
        f"{info.name}: {info.dtype} {list(info.shape)}, 파일의 {info.start:,}~{info.end - 1:,} byte"
    )
    at = info.start + token_id * info.row_bytes
    row = read_rows(path, info, [token_id])[0]
    print(f"id {token_id}의 행: {at:,} byte부터 {info.row_bytes} byte, 앞 4개 {row[:4]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ids", type=int, nargs="+", default=[2, 0, 2], help="꺼낼 token id")
    parser.add_argument("--lr", type=float, default=0.5, help="SGD 학습률")
    parser.add_argument("--model", choices=["qwen3", "gpt2"], help="실제 모델 파일 읽기")
    parser.add_argument("--token-id", type=int, default=151_645, help="읽을 행(기본 <|im_end|>)")
    args = parser.parse_args()
    if args.model:
        show_real(args.model, args.token_id)
    else:
        show_toy(args.ids, args.lr)


if __name__ == "__main__":
    main()
