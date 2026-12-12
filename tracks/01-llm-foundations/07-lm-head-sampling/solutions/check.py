"""07 과제의 답을 코드로 확인한다. lesson 폴더에서 python solutions/check.py"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

LESSON = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(LESSON), str(LESSON.parent)]

import real_model  # noqa: E402
from lm_head import QWEN3_HEAD, logits_bytes  # noqa: E402
from sampling import LOGITS, Setting, kept, shape, softmax  # noqa: E402

BF16_BYTES = 2
PROMPT = 32_768


def ramen(t: float) -> float:
    """온도 t에서 '라면'의 확률."""
    return float(shape(LOGITS, Setting(t))[0])


def top_p_first(z: np.ndarray, top_k: int, top_p: float) -> int:
    """순서를 바꿔 top-p(원래 분포에서 누적) 뒤에 top-k를 걸었을 때 남는 token 수."""
    cum = np.cumsum(np.sort(softmax(z))[::-1])
    return min(int(np.searchsorted(cum, top_p) + 1), top_k)


def exercise_1() -> None:
    lo, hi = 0.1, 1.0
    for _ in range(50):  # 둘로 나눠 찾기: ramen(t)는 t가 작을수록 크다
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ramen(mid) > 0.9 else (lo, mid)
    # 답: 경계 약 0.226, T 0.22에서 0.906, 0.23에서 0.897
    assert round(lo, 3) == 0.226 and (round(ramen(0.22), 3), round(ramen(0.23), 3)) == (
        0.906,
        0.897,
    )
    q = shape(LOGITS, Setting(0.22))
    # 답: 확률 비 = e^(0.5 / T)
    assert np.isclose(q[0] / q[1], np.exp(0.5 / 0.22))
    print(f"과제 1: 경계 T {lo:.3f}, T 0.22에서 라면 {q[0]:.3f}, 비 {q[0] / q[1]:.1f}")


def exercise_2() -> None:
    # 답: 글의 분포에서 HF 순서 1개, 순서를 바꾸면 2개
    assert kept(shape(LOGITS, Setting(1.0, 2, 0.6))) == 1 and top_p_first(LOGITS, 2, 0.6) == 2
    folder = real_model.find_local(real_model.QWEN3)
    if folder is None:
        print("과제 2: 글의 분포 HF 1개, 순서를 바꾸면 2개 (Qwen3 파일이 없어 실제 분포는 건너뜀)")
        return
    from real_lm_head import SENTENCE, run_with_norm_input

    model, tok = real_model.load_hf_model(folder), real_model.load_hf_tokenizer(folder)
    z = run_with_norm_input(model, tok(SENTENCE, return_tensors="pt").input_ids)[1][-1]
    # 답: 실제 분포에서 HF 순서 10개, 순서를 바꾸면 20개(top-p만 걸면 39개)
    assert (kept(shape(z, Setting(1.0, 20, 0.95))), top_p_first(z, 20, 0.95)) == (10, 20)
    assert kept(shape(z, Setting(1.0, top_p=0.95))) == 39
    print("과제 2: 글의 분포 HF 1개 / 바꾸면 2개, Qwen3 HF 10개 / 바꾸면 20개")


def exercise_3() -> None:
    full32 = logits_bytes(PROMPT, QWEN3_HEAD.vocab)
    full16 = logits_bytes(PROMPT, QWEN3_HEAD.vocab, BF16_BYTES)
    weights = QWEN3_HEAD.total * BF16_BYTES
    # 답: 19,914,555,392 B, 9,957,277,696 B, 마지막 하나 607,744 B, weight의 16.7배
    assert (full32, full16, logits_bytes(1, QWEN3_HEAD.vocab)) == (
        19_914_555_392,
        9_957_277_696,
        607_744,
    )
    assert (weights, round(full32 / weights, 1)) == (1_192_099_840, 16.7)
    print(f"과제 3: float32 {full32:,} B, bf16 {full16:,} B, weight의 {full32 / weights:.1f}배")


if __name__ == "__main__":
    exercise_1()
    exercise_2()
    exercise_3()
