"""prefill과 decode의 FLOP·byte와 roofline 하한이 글의 숫자와 같은지 본다.

글: 「첫 token은 왜 느리고 다음 token은 왜 빠를까?」
글의 예는 둘이다. token 4개·차원 4의 작은 예와, Qwen2.5-7B를 H100 SXM에 올린 계산이다.
"""

import pytest
from roofline import (
    AMPERE_24GB,
    H100_SXM,
    OPT125M_CPU_MEASURED,
    QWEN3_06B,
    QWEN25_7B,
    ToyExample,
    crossover_tokens,
    decode_cost,
    prefill_cost,
    qwen3_param_count,
    requests_to_match_weights,
)
from run import main as run_main
from solutions.check import main as check_main


def test_toy_prefill_and_decode():
    toy = ToyExample()
    # 글: W_Q, W_K, W_V는 값 48개, BF16로 96 byte다.
    assert toy.weight_values == 48
    assert toy.prefill().bytes == 96
    # 글: prefill은 384 FLOP를 하고 FLOP/byte는 4.0이다.
    assert toy.prefill().flop == 384
    assert toy.prefill().intensity == 4.0
    # 글: decode는 96 FLOP, FLOP/byte 1.0이다. weight를 같은 96 byte 읽고 일은 4분의 1이다.
    assert toy.decode().flop == 96
    assert toy.decode().intensity == 1.0
    # 글: decode는 앞 token 4개의 K와 V 64 byte를 더 읽는다.
    assert toy.decode_kv_bytes() == 64


def test_qwen25_7b_sizes():
    m = QWEN25_7B
    # 글: weight는 BF16로 15.23 GB, token 하나의 KV cache는 57,344 byte다.
    assert m.weight_bytes / 1e9 == pytest.approx(15.23, abs=0.005)
    assert m.kv_bytes_per_token == 57_344
    # 글: H100 SXM의 ridge는 989.4 TFLOPS / 3352 GB/s = 295 FLOP/byte다.
    assert round(H100_SXM.ridge) == 295


@pytest.mark.parametrize(
    ("n", "compute_ms", "bound_ms", "intensity"),
    [
        # 글의 표: n=128이면 연산 1.69 ms, 읽기 4.55 ms라 하한 4.55 ms, FLOP/byte 110(읽기가 정한다).
        (128, 1.69, 4.55, 110),
        # n=512이면 하한 6.81 ms, FLOP/byte 441(연산이 정한다).
        (512, 6.81, 6.81, 441),
        # n=2048이면 하한 27.87 ms, FLOP/byte 1796.
        (2048, 27.87, 27.87, 1796),
    ],
)
def test_prefill_table(n, compute_ms, bound_ms, intensity):
    cost = prefill_cost(QWEN25_7B, n)
    # 글의 prefill 표 한 줄: 연산 시간, 하한, FLOP/byte.
    assert cost.compute_ms(H100_SXM) == pytest.approx(compute_ms, abs=0.005)
    assert cost.bound_ms(H100_SXM) == pytest.approx(bound_ms, abs=0.005)
    assert round(cost.intensity) == intensity


def test_decode_at_2048():
    cost = decode_cost(QWEN25_7B, 2048)
    # 글: 문맥 2,048 token의 decode는 연산 0.015 ms, 읽기 4.58 ms, FLOP/byte 1.0이다.
    assert cost.compute_ms(H100_SXM) == pytest.approx(0.015, abs=0.0005)
    assert cost.memory_ms(H100_SXM) == pytest.approx(4.58, abs=0.005)
    assert round(cost.intensity, 1) == 1.0
    # 글: 계산 장치는 0.3%만 일한다(요청 하나, batch 1일 때).
    assert cost.compute_ms(H100_SXM) / cost.memory_ms(H100_SXM) == pytest.approx(0.003, abs=0.0005)


def test_crossover_is_344_tokens():
    # 글: prompt가 344 token부터 prefill이 compute-bound가 된다.
    assert crossover_tokens(QWEN25_7B, H100_SXM) == 344
    # 경계 바로 앞(343)은 아직 읽기가 정한다.
    before = prefill_cost(QWEN25_7B, 343)
    assert before.compute_ms(H100_SXM) < before.memory_ms(H100_SXM)


def test_ttft_vs_tpot_at_2048():
    ttft = prefill_cost(QWEN25_7B, 2048).bound_ms(H100_SXM)
    tpot = decode_cost(QWEN25_7B, 2048).bound_ms(H100_SXM)
    # 글: prompt 2,048 token이면 TTFT 하한 27.9 ms, TPOT 하한 4.58 ms, 6.1배다.
    assert round(ttft, 1) == 27.9
    assert round(tpot, 2) == 4.58
    assert round(ttft / tpot, 1) == 6.1
    # 글: token 하나당 prefill은 13.6 µs, decode는 4,579 µs라 337배다.
    per_token_prefill_us = ttft / 2048 * 1e3
    assert round(per_token_prefill_us, 1) == 13.6
    assert round(tpot * 1e3) == 4579
    assert round(tpot * 1e3 / per_token_prefill_us) == 337


def test_kv_reads_overtake_weights():
    # 글: 문맥 8,192 token 요청 하나의 KV는 0.47 GB, 요청 33개면 KV 읽기가 weight 읽기보다 많다.
    assert 8192 * QWEN25_7B.kv_bytes_per_token / 1e9 == pytest.approx(0.47, abs=0.005)
    assert requests_to_match_weights(QWEN25_7B, 8192) == 33
    # 글: KV head를 나누지 않는 MHA(KV head 28)라면 token 하나가 401,408 byte, 요청 4.6개로 넘는다.
    mha_kv = 2 * QWEN25_7B.layers * QWEN25_7B.heads * QWEN25_7B.head_dim * 2
    assert mha_kv == 401_408
    assert round(QWEN25_7B.weight_bytes / (8192 * mha_kv), 1) == 4.6


def test_qwen3_06b_from_config():
    # config.json의 크기로 센 parameter 수가 상수와 같다(이 트랙의 GPU 실행 모델).
    assert qwen3_param_count(28, 1024, 16, 8, 128, 3072, 151_936) == QWEN3_06B.params
    # 묶인 embedding: 행렬곱 parameter는 P - V·D 하나만 뺀다.
    assert QWEN3_06B.matmul_params == QWEN3_06B.params - 151_936 * 1024
    # token 하나의 KV = 2 × 28 × 8 × 128 × 2 = 114,688 byte(lesson 02에서 다시 쓴다).
    assert QWEN3_06B.kv_bytes_per_token == 114_688


def test_small_model_on_24gb_gpu():
    # 이 트랙의 GPU(24GB Ampere)는 ridge가 약 76 FLOP/byte로 H100(295)보다 낮다.
    assert round(AMPERE_24GB.ridge) == 76
    # 그래서 Qwen3-0.6B의 prefill은 102 token부터 연산이 정한다.
    assert crossover_tokens(QWEN3_06B, AMPERE_24GB) == 102
    # decode 하한은 weight 1.19 GB를 936 GB/s로 읽는 시간, 약 1.3 ms다(문맥 512).
    assert decode_cost(QWEN3_06B, 512).bound_ms(AMPERE_24GB) == pytest.approx(1.34, abs=0.01)


def test_cpu_measured_table():
    # 글의 CPU 측정표(OPT-125M): TTFT/TPOT 비 5.2, 4.9, 10.4, 15.2. 표가 한 자리로 반올림해 ±0.1을 둔다.
    ratios = [m.ratio for m in OPT125M_CPU_MEASURED]
    assert ratios == pytest.approx([5.2, 4.9, 10.4, 15.2], abs=0.1)
    # 글: prompt token 하나에 쓴 시간 2.25, 0.30, 0.18, 0.17 ms. prompt가 길수록 token당 값이 내려간다.
    per_token = [round(m.prefill_ms_per_token, 2) for m in OPT125M_CPU_MEASURED]
    assert per_token == [2.25, 0.30, 0.18, 0.17]
    # 글: 1,024 token에서 decode 한 token(11.2 ms)은 prefill의 token당 시간의 "70배 가까이"다.
    last = OPT125M_CPU_MEASURED[-1]
    assert 65 < last.tpot_ms / last.prefill_ms_per_token < 70


def test_run_prints_table(capsys):
    # run.py가 글의 기본값(Qwen2.5-7B, H100)으로 끝까지 돌고 344 token 경계를 출력하는지 본다.
    run_main([])
    out = capsys.readouterr().out
    assert "344 token" in out
    assert "decode c=2048" in out


def test_solutions_check(capsys):
    # 과제 답(solutions/answers.md)의 숫자가 코드와 어긋나지 않는지 본다.
    check_main()
    assert "모두 맞다" in capsys.readouterr().out
