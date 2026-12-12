"""lesson 01 과제의 답을 코드로 확인한다. lesson 폴더에서 `uv run python -m solutions.check`."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from roofline import (
    AMPERE_24GB,
    H100_SXM,
    QWEN3_06B,
    QWEN25_7B,
    Cost,
    Gpu,
    ModelShape,
    crossover_tokens,
    decode_cost,
    prefill_cost,
)

# 과제 1: 대역폭은 H100 SXM 그대로, BF16 FLOPS만 두 배인 가상의 GPU.
DOUBLE_FLOPS = Gpu(name="H100 x2 FLOPS", flops=2 * H100_SXM.flops, bandwidth=H100_SXM.bandwidth)
# 과제 2: decode batch를 찾을 위 끝. 이 안에서 compute-bound가 되지 않으면 "되지 않는다"로 본다.
BATCH_LIMIT = 4096
# 과제 3: GPU 기록 파일(lesson 폴더 기준).
LATENCY_LOG = Path(__file__).resolve().parent.parent / "logs" / "l01-latency.jsonl"


def batched_decode_cost(m: ModelShape, batch: int, context: int) -> Cost:
    """요청 batch개가 함께 decode할 때 한 step의 일. weight는 한 번, KV는 요청마다 읽는다."""
    one = decode_cost(m, context)
    # FLOP은 요청 수만큼, 읽기는 weight 한 번 + 요청마다 KV context개.
    return Cost(
        flop=batch * one.flop, bytes=m.weight_bytes + batch * context * m.kv_bytes_per_token
    )


def batch_to_compute_bound(m: ModelShape, gpu: Gpu, context: int) -> int | None:
    """decode가 처음 compute-bound가 되는 batch 크기. BATCH_LIMIT 안에 없으면 None."""
    for b in range(1, BATCH_LIMIT + 1):
        cost = batched_decode_cost(m, b, context)
        if cost.compute_ms(gpu) >= cost.memory_ms(gpu):
            return b
    return None


def measured_medians() -> dict[int, tuple[float, float]]:
    """GPU 기록에서 prompt 길이마다 (TTFT 중앙값, TPOT 중앙값) ms."""
    rows = [json.loads(line) for line in LATENCY_LOG.read_text().splitlines()]
    out: dict[int, tuple[float, float]] = {}
    for n in sorted({r["prompt_tokens"] for r in rows}):
        sel = [r for r in rows if r["prompt_tokens"] == n]
        out[n] = (
            statistics.median(r["ttft_ms"] for r in sel),
            statistics.median(r["tpot_ms"] for r in sel),
        )
    return out


def main() -> None:
    """과제 1~3의 답을 찍고 assert로 확인한다."""
    # 과제 1: FLOPS가 두 배면 ridge도 두 배, 경계도 거의 두 배가 된다.
    base, doubled = crossover_tokens(QWEN25_7B, H100_SXM), crossover_tokens(QWEN25_7B, DOUBLE_FLOPS)
    print(
        f"과제 1: 경계 {base} → {doubled} token (ridge {H100_SXM.ridge:.0f} → {DOUBLE_FLOPS.ridge:.0f})"
    )
    assert (base, doubled) == (344, 684)
    t512 = prefill_cost(QWEN25_7B, 512)
    print(
        f"        prompt 512의 하한 {t512.bound_ms(H100_SXM):.2f} → {t512.bound_ms(DOUBLE_FLOPS):.2f} ms"
    )
    assert (
        round(t512.bound_ms(DOUBLE_FLOPS), 2) == 4.55
    )  # 두 배 GPU에서는 512 token도 읽기가 정한다

    # 과제 2: 문맥이 짧으면 batch로 compute-bound에 닿고, 길면 KV 읽기도 같이 늘어 닿지 못한다.
    b0 = batch_to_compute_bound(QWEN25_7B, H100_SXM, 0)
    b2k = batch_to_compute_bound(QWEN25_7B, H100_SXM, 2048)
    per_request = decode_cost(QWEN25_7B, 2048).flop / (2048 * QWEN25_7B.kv_bytes_per_token)
    print(
        f"과제 2: 문맥 0이면 batch {b0}, 문맥 2048이면 {b2k} (요청 하나의 FLOP/KV byte = {per_request:.0f})"
    )
    assert b0 == 318
    assert b2k is None and per_request < H100_SXM.ridge

    # 과제 3: 잰 TPOT로 실제로 낸 대역폭과, 짧은 prompt의 고정 비용을 어림한다.
    med = measured_medians()
    ttft16, tpot16 = med[16]
    effective_bw = decode_cost(QWEN3_06B, 16 + 64).bytes / (tpot16 / 1e3)
    fixed = ttft16 - prefill_cost(QWEN3_06B, 16).bound_ms(AMPERE_24GB)
    print(
        f"과제 3: 낸 대역폭 {effective_bw / 1e9:.0f} GB/s ({effective_bw / AMPERE_24GB.bandwidth:.0%}), 고정 비용 약 {fixed:.1f} ms"
    )
    assert 450e9 < effective_bw < 520e9
    assert 5.0 < fixed < 6.5
    print("모두 맞다")


if __name__ == "__main__":
    main()
