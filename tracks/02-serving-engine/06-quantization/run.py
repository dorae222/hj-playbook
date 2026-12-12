"""lesson 06을 CPU에서 돌려 FP8 반올림, INT4 묶기, 크기 표를 찍는다.

예) python run.py
    python run.py --group 2 --linear-group 64 --util 0.9
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import quant as Q


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """손잡이를 읽는다. argv가 None이면 명령줄을 읽는다(테스트는 빈 목록을 넘긴다)."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--group", type=int, default=4, help="8x8 예제의 group 크기(K=8을 나눠야 한다)")
    p.add_argument("--linear-group", type=int, default=128, help="4096x4096 Linear의 group 크기")
    p.add_argument("--muls", type=float, nargs="+", default=[1000, 1, 0.01], help="scale 표의 배율")
    p.add_argument("--util", type=float, default=Q.DEFAULT_GPU_UTIL, help="gpu_memory_utilization")
    return p.parse_args(argv)


def show_fp8(muls: list[float]) -> None:
    """FP8 첫 행과 scale 표."""
    r = Q.fp8_quant(Q.W_FP8)
    print(f"[FP8] scale = {r.scale:.7f}, W[0]/scale = {np.round(Q.W_FP8[0] / r.scale, 2)}")
    print(f"      e4m3 = {r.codes[0]}, dequant = {np.round(r.restored[0], 5)}")
    rows = []
    for mul in muls:
        for label, scale in (("max/448", None), ("1.0", 1.0)):
            s = Q.fp8_quant(Q.W_FP8 * mul, scale)
            rows.append((f"W x {mul:g}", label, s.clipped, s.subnormal, s.zeroed, s.max_rel_err))
    cols = ["input", "scale", "clipped", "subnormal", "zero", "max_rel_err"]
    print(pd.DataFrame(rows, columns=cols).round(4).to_string(index=False))


def show_int4(group: int) -> None:
    """INT4 q, AWQ word, standard word."""
    g = Q.group_quant(Q.W_INT4, group)
    qw = Q.pack_awq(g.q)
    std = Q.awq_to_standard(qw)
    print(f"\n[INT4 g{group}] q[0,:] = {g.q[0].tolist()}, q[:,0] = {g.q[:, 0].tolist()}")
    print(
        f"  zeros[:,0] = {g.zeros[:, 0].astype(int).tolist()}, scales[:,0] = {np.round(g.scales[:, 0], 4)}"
    )
    print(f"  AWQ qweight[0,0] = 0x{int(qw[0, 0]):08x} slots {Q.slots(qw[0, 0])} shape {qw.shape}")
    print(
        f"  standard[0,0]    = 0x{int(std[0, 0]):08x} slots {Q.slots(std[0, 0])} shape {std.shape}"
    )
    print(f"  max|W - dequant| = {np.abs(Q.W_INT4 - g.dequant()).max():.4f}")


def show_sizes(linear_group: int, util: float) -> None:
    """Linear 크기 표와 KV 용량 표."""
    s = Q.linear_sizes(4096, 4096, linear_group)
    rows = [(v.name, v.total_bytes, v.bits_per_weight) for v in s.values()]
    print(f"\n[Linear 4096x4096, g{linear_group}]")
    print(pd.DataFrame(rows, columns=["format", "bytes", "bits/weight"]).to_string(index=False))
    room = Q.kv_room_upper_bound(Q.GPU_BYTES_24GB, util, Q.QWEN7B_WEIGHT_BYTES)
    print(f"\n[7B KV, util {util}] room = {room / 1e9:.2f} GB")
    rows = []
    for name, b in (("bf16", 2), ("fp8", 1)):
        per = Q.kv_bytes_per_token(Q.QWEN7B_LAYERS, Q.QWEN7B_KV_HEADS, Q.QWEN7B_HEAD_DIM, b)
        t = Q.kv_tokens_that_fit(room, per)
        rows.append((name, per, t, round(t / Q.REQUEST_TOKENS_32K, 2)))
    print(
        pd.DataFrame(rows, columns=["kv dtype", "B/token", "tokens", "32K requests"]).to_string(
            index=False
        )
    )


def main(argv: list[str] | None = None) -> None:
    """손잡이를 읽어 글의 표를 차례로 출력한다."""
    args = parse_args(argv)
    show_fp8(args.muls)
    show_int4(args.group)
    show_sizes(args.linear_group, args.util)


if __name__ == "__main__":
    main()
