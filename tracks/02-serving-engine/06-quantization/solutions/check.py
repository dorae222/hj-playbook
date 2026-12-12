"""lesson 06 과제의 답을 코드로 확인한다. lesson 폴더에서 `uv run python -m solutions.check`."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np
import quant as Q

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"


def server(cfg: str) -> Q.ServerMemory:
    """한 설정(bf16, fp8, kvfp8)의 서버 메모리 줄."""
    return Q.parse_server_log((LOG_DIR / f"l06-{cfg}.server-excerpt.log").read_text())


def tpot(cfg: str, mode: str) -> float:
    """TPOT 중앙값(ms). mode "load"는 동시 32 요청 64개, "text"는 요청 하나씩 3번."""
    rows = [json.loads(x) for x in (LOG_DIR / f"l06-{cfg}.jsonl").read_text().splitlines()]
    return statistics.median(r["tpot_ms"] for r in rows if r["mode"] == mode)


def per_row_fp8(w: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """행마다 scale을 따로 잡아 FP8로 바꾼다. (복원값, 행별 최대 상대 오차)."""
    rows = [Q.fp8_quant(w[i : i + 1]) for i in range(w.shape[0])]
    return np.vstack([r.restored for r in rows]), [r.max_rel_err for r in rows]


def main() -> None:
    """과제마다 답을 계산해 출력하고, answers.md의 값과 같은지 assert로 확인한다."""
    # 과제 1: per-tensor scale 하나 대신 행마다 scale을 두면.
    whole = Q.fp8_quant(Q.W_FP8)
    restored, rel = per_row_fp8(Q.W_FP8)
    abs_tensor = np.abs(Q.W_FP8 - whole.restored).max()
    abs_row = np.abs(Q.W_FP8 - restored).max()
    print(
        f"과제 1: 최대 절대 오차 {abs_tensor:.5f} -> {abs_row:.5f}, 행별 상대 오차 {np.round(rel, 4).tolist()}"
    )
    assert (round(abs_tensor, 5), round(abs_row, 5)) == (0.02286, 0.01643)
    assert [round(r, 4) for r in rel] == [0.0265, 0.0411, 0.0491, 0.0357]

    # 과제 2: group 크기를 바꾸면 오차와 bit가 어떻게 오가나.
    errs = [
        round(float(np.abs(Q.W_INT4 - Q.group_quant(Q.W_INT4, g).dequant()).max()), 4)
        for g in (2, 4, 8)
    ]
    print(f"과제 2: g2/g4/g8 오차 {errs}")
    assert errs == [0.0473, 0.0580, 0.0653]
    assert [Q.int4_bits_per_weight(g) for g in (32, 64, 128)] == [4.625, 4.3125, 4.15625]

    # 과제 3: --quantization fp8로 weight가 왜 절반이 되지 않나.
    p = Q.qwen3_06b_params()
    share = p["linear"] / sum(p.values())
    bf16, fp8 = Q.qwen3_06b_weight_gib(2), Q.qwen3_06b_weight_gib(1)
    print(f"과제 3: Linear 몫 {share:.3f}, 어림 {bf16:.2f} -> {fp8:.2f} GiB")
    assert (round(share, 3), round(bf16, 2), round(fp8, 2)) == (0.739, 1.11, 0.70)
    b, f = server("bf16"), server("fp8")
    assert (b.load_gib, f.load_gib, f.blocks - b.blocks) == (1.12, 0.74, 64)

    # 과제 4: FP8 KV는 왜 2배가 아니라 1.76배인가, 부하에서 TPOT는 얼마나 줄었나.
    k = server("kvfp8")
    same_bytes_tokens = 2 * b.blocks * Q.GPU_BLOCK_TOKENS  # KV 메모리가 같았다면
    print(f"과제 4: 같은 메모리면 {same_bytes_tokens} token, 실제 {k.kv_tokens} token")
    assert (same_bytes_tokens, k.kv_tokens) == (109_568, 96_256)
    assert round(b.kv_gib - k.kv_gib, 2) == 0.71 and round(k.graph_gib - b.graph_gib, 2) == 0.31
    # bf16 대비 TPOT 비율. 부하에서는 KV를 많이 읽어 FP8 KV가, 요청 하나에서는 weight를 읽는 몫이 커
    # FP8 weight가 더 줄인다.
    for mode, want in (("load", [0.90, 0.82]), ("text", [0.90, 0.98])):
        ratios = [round(tpot(c, mode) / tpot("bf16", mode), 2) for c in ("fp8", "kvfp8")]
        print(f"과제 4: {mode} TPOT 비율 fp8 {ratios[0]}, kvfp8 {ratios[1]}")
        assert ratios == want
    # 부하 중 KV 어림: 요청 32개 × 평균 576 token(prompt 512 + 출력 128의 절반) × bf16 token당 byte.
    per = Q.kv_bytes_per_token(Q.QWEN3_06B_LAYERS, Q.QWEN3_06B_KV_HEADS, Q.QWEN3_06B_HEAD_DIM, 2)
    assert round(32 * 576 * per / Q.GIB, 2) == 1.97
    print("모두 맞다")


if __name__ == "__main__":
    main()
