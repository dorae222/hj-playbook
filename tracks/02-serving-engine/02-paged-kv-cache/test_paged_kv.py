"""KV cache 크기 계산과 block 관리가 글의 숫자와 같은지 본다.

글 셋을 짝으로 한다.
- 「KV cache는 메모리를 얼마나 쓸까?」: GPT-2와 Qwen2.5-7B의 token당 byte, H100에 들어가는 요청 수
- 「KV cache를 block으로 나눠 주면 무엇이 달라질까?」: 요청 A~D, block 12개(0번은 null block), block 하나에 token 4개
- 「KV cache 크기는 왜 warmup 뒤에 정할까?」: CPU판 vLLM, Qwen2.5-0.5B, 4 GiB 컨테이너
"""

import pytest
from paged_kv import (
    GIB,
    GPU_BLOCK_SIZE,
    NULL_BLOCK_ID,
    REQUESTS,
    BlockPool,
    KVCacheManager,
    blocks_to_tokens_gib,
    fill_ratio,
    kv_bytes_per_token,
    kv_cache_tokens,
    max_concurrency,
    replay,
    requests_that_fit,
)
from run import main as run_main
from solutions.check import main as check_main

# 글: H100 80 GB에서 Qwen2.5-7B weight(7,615,616,512 parameter × 2 byte)를 뺀 나머지가 KV cache 자리다.
H100_BYTES = 80e9
QWEN25_7B_WEIGHT = 7_615_616_512 * 2


def test_gpt2_bytes_per_token():
    # 글: GPT-2는 layer 12, head 12, head_dim 64라 token 하나가 값 18,432개, BF16로 36,864 byte다.
    assert kv_bytes_per_token(12, 12, 64) // 2 == 18_432
    assert kv_bytes_per_token(12, 12, 64) == 36_864
    # 글: token 4개면 147,456 byte, 5개면 184,320 byte. 한 token마다 같은 양이 는다.
    assert 4 * kv_bytes_per_token(12, 12, 64) == 147_456
    assert 5 * kv_bytes_per_token(12, 12, 64) == 184_320
    # 글: FP32로 두면 두 배인 73,728 byte다.
    assert kv_bytes_per_token(12, 12, 64, dtype_bytes=4) == 73_728


@pytest.mark.parametrize(
    ("length", "gb", "fit_gqa", "fit_mha"),
    [
        # 글의 표: 요청 길이, 요청 하나의 KV(GB), H100에 들어가는 요청 수(KV head 4 / 28).
        (1_024, 0.059, 1_103, 157),
        (4_096, 0.235, 275, 39),
        (8_192, 0.470, 137, 19),
        (32_768, 1.879, 34, 4),
    ],
)
def test_qwen25_7b_requests_on_h100(length, gb, fit_gqa, fit_mha):
    gqa = kv_bytes_per_token(28, 4, 128)
    mha = kv_bytes_per_token(28, 28, 128)
    free = H100_BYTES - QWEN25_7B_WEIGHT
    # 글: 요청 하나의 KV 크기.
    assert length * gqa / 1e9 == pytest.approx(gb, abs=0.0005)
    # 글: GQA(KV head 4)와 MHA(KV head 28)에서 들어가는 요청 수. 7배 차이가 그대로 남는다.
    assert requests_that_fit(free, gqa, length) == fit_gqa
    assert requests_that_fit(free, mha, length) == fit_mha


def test_token_capacity_on_h100():
    free = H100_BYTES - QWEN25_7B_WEIGHT
    # 글: weight를 빼고 남은 64.77 GB에 token 1,129,477개(KV head 4), 161,353개(KV head 28)가 들어간다.
    assert round(free / 1e9, 2) == 64.77
    assert requests_that_fit(free, kv_bytes_per_token(28, 4, 128), 1) == 1_129_477
    assert requests_that_fit(free, kv_bytes_per_token(28, 28, 128), 1) == 161_353


def test_null_block_and_first_tables():
    _, log = replay()
    # 글: 0번은 null block이라 요청에게 주지 않는다. 처음 줄은 1~11이다.
    assert NULL_BLOCK_ID not in sum((t for rec in log for t in rec.tables.values()), [])
    assert BlockPool(12).free_ids() == list(range(1, 12))
    # 글: step 4의 block table은 A [1, 2, 3], D [6]이다(B가 돌려준 3번이 줄 맨 앞이라 A가 받고, D는 그다음 6번을 받는다).
    assert log[3].tables["A"] == [1, 2, 3]
    assert log[3].tables["D"] == [6]
    # 글: step 5에 C는 7번, D는 8번을 새로 받아 C [4, 5, 7], D [6, 8]이 된다.
    assert log[4].new_blocks == {"C": [7], "D": [8]}
    assert log[4].tables["C"] == [4, 5, 7]
    assert log[4].tables["D"] == [6, 8]


def test_final_free_queue_order():
    _, log = replay()
    # 글: 끝난 요청의 block은 맨 뒤 block부터 줄 앞에 선다. 마지막 줄은 [8, 6, 3, 2, 1, 7, 5, 4, 9, 10, 11]이다.
    assert log[-1].free_queue == [8, 6, 3, 2, 1, 7, 5, 4, 9, 10, 11]
    # 글: 한 step에 쓰인 block은 많아야 8개다(null block을 뺀 11개 가운데).
    assert max(sum(len(t) for t in rec.tables.values()) for rec in log) == 8


def test_new_request_reuses_front_blocks():
    kv, _ = replay()
    # 글: 다 끝난 뒤 prompt 10 token인 요청 E가 오면 줄 앞의 block 3개 [8, 6, 3]을 받는다.
    assert kv.allocate("E", 10) == [8, 6, 3]
    # 글: E의 slot mapping은 [32, 33, 34, 35, 24, 25, 26, 27, 12, 13]이다(block 번호 × 4 + 칸).
    assert kv.slot_mapping("E", range(10)) == [32, 33, 34, 35, 24, 25, 26, 27, 12, 13]


def test_contiguous_vs_blocks():
    _, log = replay()
    max_len = max(p + g for _, p, g in REQUESTS.values())
    rows = fill_ratio(log, block_size=4, max_len=max_len)
    # 글: 가장 긴 요청(A)은 prompt 6 + 생성 6 = 12 token이라, 연속 방식은 요청마다 12칸을 잡는다.
    assert max_len == 12
    # 글의 표: step마다 (찬 token, 연속 방식이 잡은 칸, block 방식이 잡은 칸).
    assert [(r.stored, r.reserved, r.held) for r in rows] == [
        (8, 24, 12),
        (16, 36, 20),
        (19, 36, 20),
        (21, 36, 24),
        (24, 36, 32),
        (17, 24, 20),
    ]
    stored, reserved, held = (
        sum(getattr(r, k) for r in rows) for k in ("stored", "reserved", "held")
    )
    # 글: 합은 105 / 192 / 128, 찬 비율은 연속 54.7%, block 82.0%다.
    assert (stored, reserved, held) == (105, 192, 128)
    assert round(stored / reserved * 100, 1) == 54.7
    assert round(stored / held * 100, 1) == 82.0
    # 글: block 방식에서 요청 하나가 비워 둔 칸은 많아야 block_size - 1 = 3이다.
    waste = max(4 * len(t) - rec.tokens[r] for rec in log for r, t in rec.tables.items())
    assert waste == 3


def test_opt13b_block_bytes():
    per_token = kv_bytes_per_token(40, 40, 128)
    # 글: OPT-13B(layer 40, head 40, head_dim 128, FP16)는 token 하나가 819,200 byte = 800 KiB다.
    assert per_token == 819_200
    assert per_token / 1024 == 800
    # 글: 2,048 token이면 1.5625 GiB, block_size 16인 block 하나는 12.5 MiB, 64면 50 MiB다.
    assert per_token * 2048 / GIB == 1.5625
    assert per_token * 16 / (1 << 20) == 12.5
    assert per_token * 64 / (1 << 20) == 50.0


def test_warmup_capacity_cpu_example():
    per_token = kv_bytes_per_token(24, 2, 64)
    # 글: Qwen2.5-0.5B는 layer 24, KV head 2, head_dim 64라 token 하나가 12,288 byte다.
    assert per_token == 12_288
    # 글: 예산 3.40 GiB에서 warmup 뒤 2.78 GiB를 빼고 남은 0.62 GiB를 128 token 단위로 내리면 54,144 token이다.
    assert kv_cache_tokens(0.62 * GIB, per_token, 128) == 54_144
    # 글: max_model_len 4,096이면 Maximum concurrency 13.22x다.
    assert round(max_concurrency(54_144, 4_096), 2) == 13.22


@pytest.mark.parametrize(
    ("tokens", "concurrency"),
    [
        # 글의 max_num_batched_tokens 표: 512 -> 57,472 token(14.03x), 2048 -> 54,144(13.22x), 8192 -> 26,752(6.53x).
        (57_472, 14.03),
        (54_144, 13.22),
        (26_752, 6.53),
    ],
)
def test_warmup_batch_shrinks_kv(tokens, concurrency):
    # 글: warmup batch가 클수록 엔진이 먼저 쓰는 메모리가 늘고 KV cache가 준다. 로그의 동시 요청 수가 그 비율이다.
    assert round(max_concurrency(tokens, 4_096), 2) == concurrency
    # 실제: CPU판은 128 token 단위로 내리므로 로그의 값은 모두 128의 배수다.
    assert tokens % 128 == 0


@pytest.mark.parametrize(
    ("util", "blocks", "tokens", "gib", "concurrency"),
    [
        # GPU 기록(logs/l02-u*.server-excerpt.log): "Extended KV cache to N blocks (X GiB)"와
        # "GPU KV cache size: T tokens, Maximum concurrency for 8,192 tokens per request: C".
        (0.25, 512, 32_768, 3.50, 4.00),
        (0.30, 688, 44_032, 4.70, 5.38),
        (0.35, 856, 54_784, 5.85, 6.69),
    ],
)
def test_gpu_log_blocks(util, blocks, tokens, gib, concurrency):
    per_token = kv_bytes_per_token(28, 8, 128)
    # Qwen3-0.6B(layer 28, KV head 8, head_dim 128, BF16)는 token 하나가 114,688 byte다.
    assert per_token == 114_688
    # block 하나(64 token)는 7 MiB다. GPU 로그의 GiB 값은 block 수 × 7 MiB다.
    assert per_token * GPU_BLOCK_SIZE == 7 << 20
    got_tokens, got_gib = blocks_to_tokens_gib(blocks, GPU_BLOCK_SIZE, per_token)
    # 로그의 token 수와 GiB, 동시 요청 수가 block 수 하나에서 모두 나온다(util은 표의 이름표다).
    assert got_tokens == tokens
    assert round(got_gib, 2) == gib
    assert round(max_concurrency(got_tokens, 8_192), 2) == concurrency


def test_gpu_profile_estimate_is_not_final():
    per_token = kv_bytes_per_token(28, 8, 128)
    # GPU 기록: util 0.35의 "Available KV cache memory: 6.37 GiB"는 warmup 전 추정이다.
    # 그대로 block으로 내렸다면 59,584 token이지만, 0.34.0은 warmup 뒤에 다시 재서 54,784 token을 잡는다.
    assert kv_cache_tokens(6.37 * GIB, per_token, GPU_BLOCK_SIZE) == 59_584
    assert blocks_to_tokens_gib(856, GPU_BLOCK_SIZE, per_token)[0] == 54_784


def test_run_prints_capacity(capsys):
    # run.py의 셋째·넷째 예가 글의 54,144 token과 GPU 로그의 54,784 token(5.85 GiB)을 내는지 본다.
    run_main(["--layers", "24"])
    assert "KV 12,288 B/token, 0.62 GiB -> 54,144 token" in capsys.readouterr().out
    run_main(
        ["--layers", "28", "--kv-heads", "8", "--head-dim", "128"]
        + ["--gpu-blocks", "856", "--unit", "64"]
    )
    assert "-> 54,784 token (5.85 GiB)" in capsys.readouterr().out


def test_manager_raises_when_blocks_run_out():
    kv = KVCacheManager(num_blocks=4, block_size=4)
    # null block을 뺀 3개, 곧 12 token까지만 줄 수 있다.
    assert kv.allocate("X", 12) == [1, 2, 3]
    # block이 모자라면 실패한다. 실제: 스케줄러가 먼저 막거나 다른 요청을 preemption한다.
    with pytest.raises(ValueError):
        kv.allocate("Y", 1)


def test_run_prints_tables(capsys):
    # run.py가 글의 6 step 재현을 끝까지 돌고 찬 비율 두 값을 출력하는지 본다.
    run_main([])
    out = capsys.readouterr().out
    assert "step 6" in out
    assert "연속(12 token씩) 54.7%, block 82.0%" in out


def test_solutions_check(capsys):
    # 과제 답(solutions/answers.md)의 숫자가 코드와 어긋나지 않는지 본다.
    check_main()
    assert "모두 맞다" in capsys.readouterr().out
