"""04 과제의 답을 코드로 확인한다. lesson 폴더에서 python solutions/check.py"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

LESSON = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(LESSON), str(LESSON.parent)]

import real_model  # noqa: E402
from extend import wavelength  # noqa: E402
from real_rope import QWEN3_HEAD_DIM, QWEN3_ROPE_THETA, capture_pre_rope  # noqa: E402
from rope import K_TOY, Q_TOY, SENT_A, inv_freq, rope_interleaved, score, words  # noqa: E402

TRAIN_LEN = 256  # 글의 학습 길이 L


def exercise_1() -> None:
    theta = inv_freq(4, 500_000.0)
    near, far = score(Q_TOY, K_TOY, 3, 1, theta), score(Q_TOY, K_TOY, 1003, 3, theta)
    # 답: 파장 4,442.9 token, 가장 큰 각도 0.36 rad, 점수 2.5045와 5.6522
    assert round(float(wavelength(theta)[1]), 1) == 4442.9
    assert round(float((TRAIN_LEN - 1) * theta[1]), 2) == 0.36
    np.testing.assert_allclose([near, far], [2.5045, 5.6522], atol=5e-5)
    print(f"과제 1: 파장 {wavelength(theta)[1]:.1f}, 거리 2 {near:.4f}, 거리 1000 {far:.4f}")


def attend(shift: int, rotate_value: bool) -> tuple[np.ndarray, np.ndarray]:
    """'the dog bites man'을 위치 shift..shift+3에 두고 돌린 attention. (출력, weight)."""
    x, theta = words(SENT_A), inv_freq(4)
    rotated = rope_interleaved(x, np.arange(4) + shift, theta)
    v = rotated if rotate_value else x
    s = rotated @ rotated.T / 2.0  # Query = Key = 입력, √4 = 2
    w = np.exp(s - s.max(axis=-1, keepdims=True))
    w /= w.sum(axis=-1, keepdims=True)
    return w @ v, w


def exercise_2() -> None:
    for rotate_value, expect_same in ((False, True), (True, False)):
        (o0, w0), (o5, w5) = attend(0, rotate_value), attend(5, rotate_value)
        # 답: weight는 두 경우 모두 그대로, 출력은 Value를 돌릴 때만 바뀐다(길이는 같다)
        assert np.allclose(w0, w5) and np.allclose(o0, o5) == expect_same
        assert np.allclose(np.linalg.norm(o0, axis=1), np.linalg.norm(o5, axis=1))
        print(f"과제 2: Value도 돌림={rotate_value}, 출력 차이 {np.abs(o0 - o5).max():.2f}")


def exercise_3(qwen3_dir: Path) -> None:
    import torch

    tok, model = real_model.load_hf_tokenizer(qwen3_dir), real_model.load_hf_model(qwen3_dir)
    ids = tok("The cat sat down", return_tensors="pt").input_ids
    with real_model.capture_attention() as post, capture_pre_rope(model) as pre, torch.no_grad():
        model(ids)
    first = max(
        max(np.abs(pre[i]["q"][:, 0] - post[i]["query"][:, 0]).max(), np.abs(pre[i]["k"][:, 0] - post[i]["key"][:, 0]).max())
        for i in range(28)
    )  # fmt: skip
    # 답: 위치 0은 회전하지 않으므로 RoPE 직전과 직후가 같다
    assert first == 0.0
    print(
        "과제 3: 첫 token의 RoPE 전후 차이",
        first,
        f"(θ 개수 {len(inv_freq(QWEN3_HEAD_DIM, QWEN3_ROPE_THETA))})",
    )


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
