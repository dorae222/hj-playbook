"""02 과제의 답을 코드로 확인한다. lesson 폴더에서 python solutions/check.py"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

LESSON = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(LESSON), str(LESSON.parent)]

import real_model  # noqa: E402
from embedding import embedding_grad  # noqa: E402
from safetensors_reader import read_header  # noqa: E402

USED_END = 151_669  # Qwen3 tokenizer가 쓰는 id의 끝(lesson 01)


def exercise_1() -> None:
    ids, grad_out = [2, 2, 2], np.ones((3, 4), np.float32)
    right = embedding_grad(ids, grad_out, 4)[2]
    wrong = np.zeros((4, 4), np.float32)
    wrong[np.asarray(ids)] += grad_out
    # 답: add.at은 [3, 3, 3, 3], fancy index 대입은 [1, 1, 1, 1]
    assert right.tolist() == [3.0] * 4 and wrong[2].tolist() == [1.0] * 4
    print("과제 1: add.at", right, "/ grad[ids] +=", wrong[2])


def exercise_2(qwen3_dir: Path) -> None:
    norms = np.linalg.norm(real_model.load_tensor(qwen3_dir, "model.embed_tokens.weight"), axis=1)
    picked = norms <= norms[USED_END:].max()  # 남는 행 중 가장 긴 행(0.3614)보다 짧거나 같은 행
    parts = (
        int(picked[:151_643].sum()),
        int(picked[151_643:USED_END].sum()),
        int(picked[USED_END:].sum()),
    )
    # 답: BPE 1,999 + 추가 token 13 + 남는 행 267 = 2,279
    assert parts == (1_999, 13, 267)
    print("과제 2: (BPE, 추가, 남는 행) =", parts, "합", sum(parts))


def exercise_3(gpt2_dir: Path) -> None:
    n, _, infos = read_header(gpt2_dir / "model.safetensors")
    start = infos["wte.weight"].start
    # 답: 14,283(8의 배수 아님), 287,223,763(4의 배수 아님)
    assert (n, n % 8, start, start % 4) == (14_283, 3, 287_223_763, 3)
    print(
        f"과제 3: header {n:,} byte(÷8 나머지 {n % 8}), wte 시작 {start:,}(÷4 나머지 {start % 4})"
    )


def main() -> None:
    exercise_1()
    qwen3_dir = real_model.find_local(real_model.QWEN3)
    gpt2_dir = real_model.find_local(real_model.GPT2)
    if qwen3_dir is None or gpt2_dir is None:
        print("과제 2, 3: 모델 파일이 없어 건너뜀")
        return
    exercise_2(qwen3_dir)
    exercise_3(gpt2_dir)


if __name__ == "__main__":
    main()
