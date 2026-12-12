"""prompt 길이마다 prefill과 decode의 roofline 하한을 표로 낸다.

    uv run python run.py                                  # 글의 예: Qwen2.5-7B, H100 SXM
    uv run python run.py --model qwen3-0.6b --gpu ampere-24gb --prompt-lens 128 2048 8192

표의 열
- compute_ms, memory_ms: 연산만 볼 때와 읽기만 볼 때의 시간(ms)
- bound_ms: 둘 중 큰 쪽. 실제 시간은 이보다 길다(하한)
- flop_per_byte: 산술 강도. GPU의 ridge보다 크면 compute, 작으면 memory가 시간을 정한다
"""

from __future__ import annotations

import argparse

from roofline import (
    AMPERE_24GB,
    H100_SXM,
    QWEN3_06B,
    QWEN25_7B,
    Cost,
    Gpu,
    crossover_tokens,
    decode_cost,
    prefill_cost,
)

MODELS = {"qwen2.5-7b": QWEN25_7B, "qwen3-0.6b": QWEN3_06B}
GPUS = {"h100-sxm": H100_SXM, "ampere-24gb": AMPERE_24GB}


def row(label: str, cost: Cost, gpu: Gpu) -> str:
    """표 한 줄. 어느 쪽이 시간을 정하는지도 적는다."""
    side = "compute" if cost.compute_ms(gpu) >= cost.memory_ms(gpu) else "memory"
    return (
        f"{label:<16} {cost.compute_ms(gpu):>11.3f} {cost.memory_ms(gpu):>10.2f} "
        f"{cost.bound_ms(gpu):>9.2f} {cost.intensity:>14.1f}  {side}"
    )


def main(argv: list[str] | None = None) -> None:
    """손잡이를 읽어 표를 출력한다."""
    p = argparse.ArgumentParser(description="prefill과 decode의 roofline 하한")
    p.add_argument("--model", choices=MODELS, default="qwen2.5-7b")
    p.add_argument("--gpu", choices=GPUS, default="h100-sxm")
    p.add_argument("--prompt-lens", type=int, nargs="+", default=[128, 512, 2048])
    p.add_argument("--context", type=int, default=2048, help="decode할 때 앞에 쌓인 KV token 수")
    args = p.parse_args(argv)
    m, gpu = MODELS[args.model], GPUS[args.gpu]

    print(
        f"{m.name} on {gpu.name}: weight {m.weight_bytes / 1e9:.2f} GB, KV {m.kv_bytes_per_token:,} B/token"
    )
    print(
        f"ridge = {gpu.ridge:.0f} FLOP/byte, prefill이 compute-bound가 되는 길이 = {crossover_tokens(m, gpu)} token"
    )
    print(
        f"{'':<16} {'compute_ms':>11} {'memory_ms':>10} {'bound_ms':>9} {'flop_per_byte':>14}  side"
    )
    for n in args.prompt_lens:
        print(row(f"prefill n={n}", prefill_cost(m, n), gpu))
    dec = decode_cost(m, args.context)
    print(row(f"decode c={args.context}", dec, gpu))
    # TTFT 하한과 TPOT 하한의 비. 같은 prompt 길이로 비교해야 뜻이 있다.
    if args.context in args.prompt_lens:
        ttft = prefill_cost(m, args.context).bound_ms(gpu)
        print(f"TTFT/TPOT 하한 비 = {ttft / dec.bound_ms(gpu):.1f} (prompt {args.context} token)")


if __name__ == "__main__":
    main()
