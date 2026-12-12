"""quant.py가 글의 숫자를 그대로 내는지 지킨다.

글 A: 「--quantization awq_marlin을 주면 Marlin kernel로 갈까?」 시리즈(크기, INT4 묶기, FP8 scale, KV block)
글 B: 「Ampere GPU에서 FP8 KV cache를 켜면 무엇이 달라질까?」(E4M3 눈금, 32K 요청 수)
GPU 기록(logs/l06-*)은 Qwen3-0.6B를 bf16, --quantization fp8, --kv-cache-dtype fp8로 띄운 값이다.
"""

import json
import statistics
from pathlib import Path

import numpy as np
import pytest
import quant as Q
from run import main as run_main
from solutions.check import main as check_main

# ---------------------------------------------------------------- E4M3 눈금


def test_e4m3_grid_edges() -> None:
    # 글 B: 가장 큰 수 448, 0이 아닌 가장 작은 수 0.002쯤(2^-9), 그 절반 아래는 0.
    assert Q.to_e4m3(np.array([1000.0]))[0] == 448.0
    assert Q.to_e4m3(np.array([Q.E4M3_MIN_SUBNORMAL]))[0] == pytest.approx(0.001953125)
    assert Q.to_e4m3(np.array([-0.0001]))[0] == 0.0


def test_e4m3_key_values_post_b() -> None:
    # 글 B의 표: bf16 Key 네 개가 가장 가까운 E4M3 눈금으로 옮겨 간다.
    keys = np.array([0.3496, -0.7617, -0.2949, -3.3906])
    assert Q.to_e4m3(keys).tolist() == [0.34375, -0.75, -0.28125, -3.5]


def test_e4m3_round_half_to_even() -> None:
    # 두 눈금의 한가운데는 짝수 쪽으로 간다(torch.float8_e4m3fn과 같은 규칙). 17은 16과 18의 가운데다.
    assert Q.to_e4m3(np.array([17.0, 19.0])).tolist() == [16.0, 20.0]


# ---------------------------------------------------------------- FP8 per-tensor


def test_fp8_row0_post_a() -> None:
    # 글 A: scale 0.71/448, 첫 행 W/scale -> [256, -192, 416, 52], 복원값 네 개.
    r = Q.fp8_quant(Q.W_FP8)
    assert r.scale == pytest.approx(0.0015848, abs=1e-7)
    assert r.codes[0].tolist() == [256, -192, 416, 52]
    assert np.round(r.restored[0], 5).tolist() == [0.40571, -0.30429, 0.65929, 0.08241]


def test_fp8_errors_post_a() -> None:
    # 글 A: 최대 절대 오차 0.02286, 최대 상대 오차 0.0491.
    r = Q.fp8_quant(Q.W_FP8)
    assert np.abs(Q.W_FP8 - r.restored).max() == pytest.approx(0.02286, abs=1e-5)
    assert r.max_rel_err == pytest.approx(0.0491, abs=1e-4)


@pytest.mark.parametrize(
    ("mul", "scale", "clipped", "subnormal", "zeroed", "rel"),
    [
        (1000, None, 0, 0, 0, 0.0491),
        (1000, 1.0, 4, 0, 0, 0.3690),
        (1, None, 0, 0, 0, 0.0491),
        (1, 1.0, 0, 0, 0, 0.0566),
        (0.01, None, 0, 0, 0, 0.0491),
        (0.01, 1.0, 0, 16, 4, 1.0000),
    ],
)
def test_scale_table_post_a(mul, scale, clipped, subnormal, zeroed, rel) -> None:
    # 글 A의 scale 표 여섯 행: max/448이면 크기와 상관없이 0.0491, scale 1.0이면 크면 잘리고 작으면 0이 된다.
    r = Q.fp8_quant(Q.W_FP8 * mul, scale)
    assert (r.clipped, r.subnormal, r.zeroed) == (clipped, subnormal, zeroed)
    assert r.max_rel_err == pytest.approx(rel, abs=1e-4)


# ---------------------------------------------------------------- group INT4


@pytest.fixture(scope="module")
def g4() -> Q.GroupQuant:
    return Q.group_quant(Q.W_INT4, 4)


def test_int4_codes_post_a(g4: Q.GroupQuant) -> None:
    # 글 A: q의 첫 행과 첫 열, 첫 열의 zero와 scale.
    assert g4.q[0].tolist() == [2, 5, 0, 0, 9, 10, 0, 0]
    assert g4.q[:, 0].tolist() == [2, 12, 0, 15, 1, 13, 0, 5]
    assert g4.zeros[:, 0].tolist() == [10, 15]
    assert g4.scales[:, 0].tolist() == pytest.approx([0.0707, 0.0227], abs=5e-5)


def test_int4_error_bound_post_a(g4: Q.GroupQuant) -> None:
    # 글 A: 복원 오차 최대 0.0580. 0을 범위에 넣고 잘림이 없으면 오차는 scale/2(최대 0.0663)를 넘지 않는다.
    err = np.abs(Q.W_INT4 - g4.dequant()).max()
    assert err == pytest.approx(0.0580, abs=1e-4)
    assert err <= g4.scales.max() / 2


def test_awq_pack_post_a(g4: Q.GroupQuant) -> None:
    # 글 A: AWQ qweight[0,0] = 0x0a050902, slot에는 열 0,2,4,6,1,3,5,7 순서로 앉는다.
    qw = Q.pack_awq(g4.q)
    assert qw.shape == (8, 1)
    assert int(qw[0, 0]) == 0x0A050902
    assert Q.slots(qw[0, 0]) == [2, 0, 9, 0, 5, 0, 10, 0]
    assert Q.pack_awq(g4.zeros.astype(np.uint32)).shape == (2, 1)  # qzeros (K/G, N/8)


def test_standard_repack_post_a(g4: Q.GroupQuant) -> None:
    # 글 A: standard 배치는 (K/8, N), 첫 word는 첫 열 input 8개를 순서대로 담은 0x50d1f0c2.
    std = Q.awq_to_standard(Q.pack_awq(g4.q))
    assert std.shape == (1, 8)
    assert int(std[0, 0]) == 0x50D1F0C2
    assert Q.slots(std[0, 0]) == g4.q[:, 0].tolist()
    assert (Q.unpack_standard(std) == g4.q).all()  # 다시 묶어도 값은 그대로다


# ---------------------------------------------------------------- 크기


def test_linear_sizes_post_a() -> None:
    # 글 A: 4096 × 4096, g128. BF16 33,554,432 B, AWQ 8,716,288 B(4.15625 bit, 0.2598배), FP8 16,777,216 + 4 B.
    s = Q.linear_sizes(4096, 4096, 128)
    assert s["bf16"].total_bytes == 33_554_432
    assert s["awq"].total_bytes == 8_716_288
    assert s["awq"].bits_per_weight == 4.15625
    assert round(s["awq"].total_bytes / s["bf16"].total_bytes, 4) == 0.2598
    assert s["fp8"].total_bytes == 16_777_216 + 4
    # scale과 zero가 차지하는 몫: 8,716,288 - 8,388,608 = 327,680 B.
    assert s["awq"].total_bytes - 4096 * 512 * 4 == 327_680


def test_group_size_bits_post_a() -> None:
    # 글 A: group이 작을수록 scale과 zero가 늘어난다. g32 4.625, g64 4.3125, g128 4.15625 bit.
    assert [Q.int4_bits_per_weight(g) for g in (32, 64, 128)] == [4.625, 4.3125, 4.15625]


def test_70b_weights_post_a() -> None:
    # 글 A: 700억 parameter는 BF16 140.00 GB, AWQ g128 36.37 GB, FP8 70.00 GB.
    n = 70e9
    assert round(n * 2 / 1e9, 2) == 140.00
    assert round(n * Q.int4_bits_per_weight(128) / 8 / 1e9, 2) == 36.37
    assert round(n * 1 / 1e9, 2) == 70.00


def test_kv_block_post_a() -> None:
    # 글 A: KV head 8, block 64 token, K+V head 128+128. layer 하나의 block은 bf16 262,144 B, fp8 131,072 B.
    assert Q.kv_block_bytes(8, 64, 256, 2) == 262_144
    assert Q.kv_block_bytes(8, 64, 256, 1) == 131_072


def test_kv_tokens_in_4gib_post_a() -> None:
    # 글 A: layer 32개면 token 하나에 bf16 131,072 B, fp8 65,536 B. 4 GiB에 32,768(512 block), 65,536(1,024 block).
    bf16 = Q.kv_bytes_per_token(32, 8, 128, 2)
    fp8 = Q.kv_bytes_per_token(32, 8, 128, 1)
    assert (bf16, fp8) == (131_072, 65_536)
    assert Q.kv_tokens_that_fit(4 * 2**30, bf16) == 32_768
    assert Q.kv_tokens_that_fit(4 * 2**30, fp8) == 65_536
    assert (32_768 // 64, 65_536 // 64) == (512, 1_024)


def test_fp8_kv_capacity_post_b() -> None:
    # 글 B: 7B 모델 token 하나의 KV bf16 57,344 B, fp8 28,672 B. 남는 메모리 6.85 GB에
    # bf16 119,433 token(32K 요청 3.64개), fp8 238,866 token(7.29개). 요청 네 개에 7.52 GB와 3.76 GB.
    room = Q.kv_room_upper_bound(Q.GPU_BYTES_24GB, Q.DEFAULT_GPU_UTIL, Q.QWEN7B_WEIGHT_BYTES)
    assert round(room / 1e9, 2) == 6.85
    rows = []
    for dtype_bytes in (2, 1):
        per = Q.kv_bytes_per_token(
            Q.QWEN7B_LAYERS, Q.QWEN7B_KV_HEADS, Q.QWEN7B_HEAD_DIM, dtype_bytes
        )
        tokens = Q.kv_tokens_that_fit(room, per)
        four = 4 * Q.REQUEST_TOKENS_32K * per / 1e9
        rows.append((per, tokens, round(tokens / Q.REQUEST_TOKENS_32K, 2), round(four, 2)))
    assert rows == [(57_344, 119_433, 3.64, 7.52), (28_672, 238_866, 7.29, 3.76)]


def test_run_prints_tables(capsys):
    # run.py가 FP8, INT4, 크기, KV 표를 끝까지 내고 글의 값(0x0a050902, 6.85 GB)을 찍는지 본다.
    run_main([])
    out = capsys.readouterr().out
    assert "0x0a050902" in out
    assert "0x50d1f0c2" in out
    assert "room = 6.85 GB" in out


# ---------------------------------------------------------------- GPU 기록(logs/l06-*)

LOGS = Path(__file__).resolve().parent / "logs"
CONFIGS = ("bf16", "fp8", "kvfp8")


def _server(cfg: str) -> Q.ServerMemory:
    return Q.parse_server_log((LOGS / f"l06-{cfg}.server-excerpt.log").read_text())


def _rows(cfg: str) -> list[dict]:
    return [json.loads(x) for x in (LOGS / f"l06-{cfg}.jsonl").read_text().splitlines()]


@pytest.mark.parametrize(
    ("cfg", "load", "graph", "blocks", "kv_gib", "tokens", "backend"),
    [
        ("bf16", 1.12, 0.42, 856, 5.85, 54_784, "FLASH_ATTN"),
        ("fp8", 0.74, 0.42, 920, 6.29, 58_880, "FLASH_ATTN"),
        ("kvfp8", 1.12, 0.73, 1504, 5.14, 96_256, "FLASHINFER"),
    ],
)
def test_gpu_server_memory(cfg, load, graph, blocks, kv_gib, tokens, backend) -> None:
    # 세 서버의 메모리 줄. 글 A·B가 말한 "weight가 줄면 KV가 늘고, KV를 fp8로 두면 token이 는다"의 실측이다.
    s = _server(cfg)
    assert (s.load_gib, s.graph_gib, s.blocks, s.kv_gib, s.kv_tokens) == (
        load,
        graph,
        blocks,
        kv_gib,
        tokens,
    )
    assert s.backend == backend
    assert s.kv_tokens == s.blocks * Q.GPU_BLOCK_TOKENS  # block 하나 = 64 token
    # 로그의 GiB를 Qwen3-0.6B KV 공식으로 다시 계산해도 같다(kvfp8만 1 byte).
    assert round(Q.kv_gib_from_blocks(s.blocks, 1 if cfg == "kvfp8" else 2), 2) == kv_gib


def test_gpu_kv_fp8_not_double() -> None:
    # 글 B는 FP8 KV면 token이 2배라고 계산한다. 실제 서버는 1.76배다. KV에 쓴 메모리가
    # 5.85 -> 5.14 GiB로 줄었기 때문이다(FlashInfer로 바뀌며 CUDA graph 0.42 -> 0.73 GiB, warmup 뒤 남은
    # 메모리 21.33 -> 20.6 GiB). 처음 어림(Available KV)은 둘 다 6.37 GiB라 최종 값과 다르다.
    bf16, kv = _server("bf16"), _server("kvfp8")
    assert round(kv.kv_tokens / bf16.kv_tokens, 2) == 1.76
    assert round(2 * kv.kv_gib / bf16.kv_gib, 2) == 1.76
    assert (bf16.estimate_gib, kv.estimate_gib) == (6.37, 6.37)
    assert (bf16.free_after_warmup_gib, kv.free_after_warmup_gib) == (21.33, 20.6)
    assert (bf16.concurrency, kv.concurrency) == (6.69, 11.75)


def test_gpu_fp8_weight_only_marlin() -> None:
    # 글 A의 표: FP8 W8A8은 compute capability 8.9 이상에서만, 그 아래에서는 W8A16 Marlin으로 곱한다.
    log = (LOGS / "l06-fp8.server-excerpt.log").read_text()
    assert "Selected MarlinFP8ScaledMMLinearKernel" in log
    assert "Weight-only FP8 compression will be used leveraging the Marlin kernel" in log
    # 글 B: Ampere에서 FP8 KV를 켜면 FlashInfer가 맡고, Query는 bf16으로 둔 채 KV만 fp8로 담는다.
    kv = (LOGS / "l06-kvfp8.server-excerpt.log").read_text()
    assert "kv_cache_dtype=torch.float8_e4m3fn, arch=sm86" in kv
    assert "decode=torch.bfloat16" in kv


@pytest.mark.parametrize(
    ("cfg", "tpot", "e2e", "tok_s"),
    [("bf16", 7.45, 1064, 3778), ("fp8", 6.70, 976, 4115), ("kvfp8", 6.08, 889, 4519)],
)
def test_gpu_load_latency(cfg, tpot, e2e, tok_s) -> None:
    # 동시 32, 요청 64개(prompt 512, 출력 128)의 중앙값. 세 설정 모두 64개를 다 받았다.
    rows = _rows(cfg)
    load = [r for r in rows if r["mode"] == "load"]
    total = next(r for r in rows if r["mode"] == "load_total")
    assert len(load) == 64
    assert round(statistics.median(r["tpot_ms"] for r in load), 2) == tpot
    assert round(statistics.median(r["e2e_ms"] for r in load)) == e2e
    assert round(total["output_tok_per_s"]) == tok_s


def test_gpu_weight_estimate() -> None:
    # Qwen3-0.6B는 parameter 596,049,920개이고 Linear가 73.9%다. FP8 weight 양자화는 Linear만 바꾸므로
    # 어림은 1.11 -> 0.70 GiB이고, 로그는 1.12 -> 0.74 GiB다. 절반(0.56)까지 줄지 않는다.
    p = Q.qwen3_06b_params()
    assert sum(p.values()) == 596_049_920
    assert round(Q.qwen3_06b_weight_gib(2), 2) == 1.11
    assert round(Q.qwen3_06b_weight_gib(1), 2) == 0.70
    assert abs(Q.qwen3_06b_weight_gib(2) - _server("bf16").load_gib) < 0.02
    assert abs(Q.qwen3_06b_weight_gib(1) - _server("fp8").load_gib) < 0.05


def test_gpu_text_same_answer_start() -> None:
    # 같은 질문(64 token, 3번)에 세 설정이 같은 첫 문장으로 답한다. 양자화가 답을 크게 바꾸지 않았다는 표시다.
    first = {cfg: _rows(cfg)[0]["text"].split(" because")[0] for cfg in CONFIGS}
    assert set(first.values()) == {" The sky appears blue during the day"}
    for cfg in CONFIGS:
        text = [r for r in _rows(cfg) if r["mode"] == "text"]
        assert [r["output_tokens"] for r in text] == [64, 64, 64]


def test_solutions_check(capsys):
    # 과제 답(solutions/answers.md)의 숫자가 코드와 어긋나지 않는지 본다.
    check_main()
    assert "모두 맞다" in capsys.readouterr().out
