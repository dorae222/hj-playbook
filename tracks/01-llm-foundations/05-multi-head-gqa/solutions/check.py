"""05 과제의 답을 코드로 확인한다. lesson 폴더에서 python solutions/check.py"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

LESSON = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(LESSON), str(LESSON.parent)]

import real_model  # noqa: E402
from kv_cache import GB, QWEN3_06B  # noqa: E402
from mha import K_TOY, Q_LAST, V_TOY, W_O, multi_head  # noqa: E402
from real_gqa import cache_report  # noqa: E402

QWEN3_PARAMS = 596_049_920  # lesson 02에서 config로 센 parameter 수
HIDDEN = 1024  # Qwen3-0.6B hidden_size


def exercise_1() -> None:
    concat, weights = multi_head(Q_LAST, K_TOY, V_TOY, 4)
    # 답: head 1, 3은 0.948로 쏠리고, head 2, 4는 고르게 0.25
    np.testing.assert_allclose(weights[0], [0.948, 0.017, 0.017, 0.017], atol=5e-4)
    np.testing.assert_allclose(weights[1], 0.25)
    np.testing.assert_allclose(concat @ W_O, [1.948, 1.25, 0.035, 0.75], atol=5e-4)
    print("과제 1:", [w.round(3) for w in weights], (concat @ W_O).round(3))


def exercise_2() -> None:
    mqa = replace(QWEN3_06B, kv_heads=1)
    saved = (HIDDEN - mqa.kv_heads * mqa.head_dim) * HIDDEN * 2  # k_proj와 v_proj
    # 답: 14,336 byte/token, 40,960 token 0.587 GB, layer당 parameter 1,835,008개 감소
    assert mqa.bytes_per_token() == 14_336 and round(mqa.cache_bytes(40_960) / GB, 3) == 0.587
    assert saved == 1_835_008
    print(
        f"과제 2: {mqa.bytes_per_token():,} byte/token, {mqa.cache_bytes(40_960) / GB:.3f} GB, parameter -{saved:,}"
    )


def exercise_3(qwen3_dir: Path | None) -> None:
    weight_bytes = QWEN3_PARAMS * 2
    cross = -(-weight_bytes // QWEN3_06B.bytes_per_token())  # 올림
    # 답: 10,395 token, 요청 8개 × 4,096 token = 3.758 GB
    assert cross == 10_395 and round(QWEN3_06B.cache_bytes(4096, batch=8) / GB, 3) == 3.758
    print(f"과제 3: {cross:,} token, {QWEN3_06B.cache_bytes(4096, batch=8) / GB:.3f} GB")
    if qwen3_dir is None:
        print("과제 3의 측정: 모델 파일이 없어 건너뜀")
        return
    tok, model = real_model.load_hf_tokenizer(qwen3_dir), real_model.load_hf_model(qwen3_dir)
    measured, _ = cache_report(model, tok("The cat sat down", return_tensors="pt").input_ids)
    # 답: float32 4 token = 4 × 229,376 = 917,504 byte
    assert measured == 4 * replace(QWEN3_06B, bytes_per_value=4).bytes_per_token() == 917_504
    print(f"과제 3의 측정: {measured:,} byte")


def main() -> None:
    exercise_1()
    exercise_2()
    exercise_3(real_model.find_local(real_model.QWEN3))


if __name__ == "__main__":
    main()
