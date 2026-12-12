"""03 과제의 답을 코드로 확인한다. lesson 폴더에서 python solutions/check.py"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

LESSON = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(LESSON), str(LESSON.parent)]

import real_model  # noqa: E402
from attention import X, attention, causal_mask, project, softmax  # noqa: E402

KV_HEADS = 8  # Qwen3-0.6B num_key_value_heads


def exercise_1() -> None:
    q, k, v = project(X)
    w = softmax(q @ k.T)[3]  # √d로 나누지 않은 '싶다'의 weight
    # 답: 0.3655, 0.1345, 0.1345, 0.3655 / 출력 (1, 0.5379, 0.7311, 1.2311)
    np.testing.assert_allclose(w, [0.3655, 0.1345, 0.1345, 0.3655], atol=5e-5)
    np.testing.assert_allclose(w @ v, [1.0, 0.5379, 0.7311, 1.2311], atol=5e-5)
    print("과제 1:", w.round(4), (w @ v).round(4), "/ Qwen3 scale", round(128**-0.5, 4))


def exercise_2() -> None:
    q, k, v = project(X)
    every = np.ones((4, 4), dtype=bool)
    with np.errstate(invalid="ignore"):
        inf_row = attention(q, k, v, every)[1][0]
    min_row = attention(q, k, v, every, fill=np.finfo(np.float64).min)[1][0]
    # 답: -inf는 nan, 가장 작은 유한한 수는 고른 0.25
    assert np.isnan(inf_row).all() and np.allclose(min_row, 0.25)
    print("과제 2: -inf", inf_row, "/ finfo.min", min_row)


def exercise_3(qwen3_dir: Path) -> None:
    import torch

    tok, model = real_model.load_hf_tokenizer(qwen3_dir), real_model.load_hf_model(qwen3_dir)
    ids = tok("The cat sat down", return_tensors="pt").input_ids
    with real_model.capture_attention() as records, torch.no_grad():
        model(ids)
    r, head = records[0], 5
    diffs = {}
    for label, kv in (("h // 2", head // 2), ("h % 8", head % KV_HEADS)):
        _, w = attention(r["query"][head], r["key"][kv], r["value"][kv], causal_mask(ids.shape[1]))
        diffs[label] = float(np.abs(w - r["weights"][head]).max())
    # 답: h // 2는 오차 수준, h % 8은 0.8 넘게 다르다
    assert diffs["h // 2"] < 1e-5 and diffs["h % 8"] > 0.5
    print("과제 3:", {k: f"{v:.1e}" for k, v in diffs.items()})


def main() -> None:
    exercise_1()
    exercise_2()
    qwen3_dir = real_model.find_local(real_model.QWEN3)
    if qwen3_dir is None:
        print("과제 3: 모델 파일이 없어 건너뜀")
        return
    exercise_3(qwen3_dir)


if __name__ == "__main__":
    main()
