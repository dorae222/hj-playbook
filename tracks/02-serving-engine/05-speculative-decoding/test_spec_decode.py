"""speculative decoding 모형이 글의 표와 같은 값을 내는지 본다.

짝이 되는 글
- 「Speculative Decoding」(Leviathan 외 논문 정리): 수락 규칙 표, 기대 token 수, γ 표, 논문 Table 1
- 「모델 없이 추측 디코딩을 할 수 있을까? (n-gram과 prompt lookup)」: JSON 예제의 호출 표
- 「speculative decoding을 켜면 큰 모델 한 번에 token이 몇 개 나올까? (vLLM에서 켜고 세기)」: 지표 계산.
  GPU 기록(logs/l05-*)은 같은 설정(draft 3개, n-gram 2~4)을 Qwen3-0.6B에 켠 값이다.
"""

import json
import re
import statistics
from pathlib import Path

import numpy as np
import pytest
from run import main as run_main
from solutions.check import main as check_main
from spec_decode import (
    SpecStats,
    accept_rule,
    best_gamma,
    empirical,
    expected_tokens,
    ngram_draft,
    ops_factor,
    prompt_lookup,
    speedup,
    stats_delta,
    stats_from_histogram,
    stats_from_metrics,
)

# 「Speculative Decoding」 글의 5 token 분포. 맑다, 흐리다, 춥다, 덥다, 좋다.
Q = np.array([0.20, 0.45, 0.10, 0.20, 0.05])
P = np.array([0.40, 0.25, 0.20, 0.10, 0.05])


def test_accept_rule_table():
    rule = accept_rule(P, Q)
    # 글의 표: 수락 확률 1.000, 0.556, 1.000, 0.500, 1.000.
    assert np.round(rule.accept, 3).tolist() == [1.0, 0.556, 1.0, 0.5, 1.0]
    # 글: p' = 0.667, 0, 0.333, 0, 0.
    assert np.round(rule.residual, 3).tolist() == [0.667, 0.0, 0.333, 0.0, 0.0]
    # 글: α = Σ min(p, q) = 0.70, 1 - α = Σ max(0, p - q) = 0.30.
    assert rule.alpha == pytest.approx(0.70)
    assert np.maximum(0, P - Q).sum() == pytest.approx(0.30)


def test_accept_rule_keeps_target_distribution():
    rule = accept_rule(P, Q)
    # 글: 수락 경로 + 거절 경로 = p. 차이는 부동소수점 오차(1e-16 수준)뿐이다.
    total = Q * rule.accept + (1 - rule.alpha) * rule.residual
    assert np.abs(total - P).max() < 1e-12


def test_sampling_matches_p():
    freq, acc = empirical(P, Q, 200_000, seed=0)
    # 글: 20만 번 뽑은 빈도와 p의 차이는 최대 0.0011, 수락 비율 0.6999. seed가 달라도 0.005 안에 든다.
    assert np.abs(freq - P).max() < 0.005
    assert acc == pytest.approx(0.70, abs=0.005)


def test_expected_tokens_examples():
    # 글: α = 0.8, γ = 4의 다섯 항을 더하면 3.36, 상한 1/(1 - α) = 5.
    assert round(expected_tokens(0.8, 4), 2) == 3.36
    assert expected_tokens(0.8, 200) == pytest.approx(5.0)


@pytest.mark.parametrize(
    ("gamma", "tokens", "cost", "speed"),
    [
        # 글의 γ 표(α = 0.8, c = 0.1): 기대 token, step 비용, Speedup.
        (2, 2.44, 1.2, 2.03),
        (4, 3.36, 1.4, 2.40),
        (6, 3.95, 1.6, 2.47),
        (8, 4.33, 1.8, 2.40),
        (12, 4.73, 2.2, 2.15),
        (16, 4.89, 2.6, 1.88),
    ],
)
def test_gamma_table(gamma, tokens, cost, speed):
    assert round(expected_tokens(0.8, gamma), 2) == tokens
    assert round(gamma * 0.1 + 1, 1) == cost
    assert round(speedup(0.8, gamma, 0.1), 2) == speed


@pytest.mark.parametrize(
    ("c", "gamma", "speed"),
    [
        # 글 그림 8: c = 0.1이면 γ = 6(2.47배), 0.05면 γ = 8(3.09배), 0.3이면 γ = 3(1.55배)이 가장 빠르다.
        (0.1, 6, 2.47),
        (0.05, 8, 3.09),
        (0.3, 3, 1.55),
    ],
)
def test_best_gamma_moves_with_cost(c, gamma, speed):
    assert best_gamma(0.8, c) == gamma
    assert round(speedup(0.8, gamma, c), 2) == speed


@pytest.mark.parametrize(
    ("alpha", "gamma", "ops", "speed"),
    [
        # 글의 "논문 Table 1 (c = 0)과 대조": 연산량, 속도.
        (0.6, 2, 1.53, 1.96),
        (0.7, 3, 1.58, 2.53),
        (0.8, 2, 1.23, 2.44),
        (0.8, 5, 1.63, 3.69),
        (0.9, 2, 1.11, 2.71),
        (0.9, 10, 1.60, 6.86),
    ],
)
def test_paper_table_1(alpha, gamma, ops, speed):
    assert round(ops_factor(alpha, gamma), 2) == ops
    # c = 0이면 속도 배수가 곧 기대 token 수다.
    assert round(speedup(alpha, gamma, 0.0), 2) == speed


# 「모델 없이 추측 디코딩을 할 수 있을까?」의 JSON 예제. 단어와 기호 하나가 token 하나다.
JSON_PROMPT = [
    "{",
    '"name"',
    ":",
    '"kim"',
    ",",
    '"city"',
    ":",
    '"seoul"',
    "}",
    "name을",
    "lee로",
    "바꿔",
]
JSON_TARGET = ["{", '"name"', ":", '"lee"', ",", '"city"', ":", '"seoul"', "}", "<eos>"]


def test_json_example_sizes():
    # 글: prompt는 token 12개, target 출력은 <eos>까지 10개.
    assert (len(JSON_PROMPT), len(JSON_TARGET)) == (12, 10)


def test_prompt_lookup_calls():
    calls = prompt_lookup(JSON_PROMPT, JSON_TARGET, min_n=1, max_n=2, k=3)
    # 글의 호출 표: 찾은 n-gram, 초안, 수락, 이번 호출로 확정된 token.
    rows = [(c.draft.tokens, c.accepted, c.emitted) for c in calls]
    assert rows == [
        ((), 0, ["{"]),
        (('"name"', ":", '"kim"'), 2, ['"name"', ":", '"lee"']),
        ((), 0, [","]),
        (('"city"', ":", '"seoul"'), 3, ['"city"', ":", '"seoul"', "}"]),
        (("name을", "lee로", "바꿔"), 0, ["<eos>"]),
    ]
    # 글: 호출 5에서 찾은 n-gram은 '"seoul" }'(2 token)다. 긴 n-gram부터 찾는다.
    assert calls[4].draft.n == 2
    # 글: target 호출 5번으로 token 10개, 초안 9개 중 5개 수락(55.6%).
    drafted = sum(len(c.draft.tokens) for c in calls)
    accepted = sum(c.accepted for c in calls)
    assert (len(calls), sum(len(c.emitted) for c in calls)) == (5, 10)
    assert (drafted, accepted) == (9, 5)
    assert round(100 * accepted / drafted, 1) == 55.6


def test_rightmost_vs_leftmost():
    ctx = ["a", "b", "x", "a", "b", "y", "a", "b"]
    # 글: 같은 n-gram이 여러 곳에 있으면 vLLM은 가장 오른쪽, Transformers는 가장 왼쪽을 고른다.
    assert ngram_draft(ctx, 1, 2, 1).tokens == ("y",)
    assert ngram_draft(ctx, 1, 2, 1, rightmost=False).tokens == ("x",)


def test_ngram_excludes_its_own_tail():
    # 글: 방금 쓴 조각 자신은 빼고 찾는다. 앞에 같은 조각이 없으면 초안이 없다.
    assert ngram_draft(["p", "q", "r"], 1, 2, 3).n == 0


def test_vllm_metrics_copy_request():
    s = SpecStats()
    for _ in range(12):
        s.observe(3, 3)
    # vLLM 글의 첫 요청: 확인 12번, draft 36, 받아들인 36, 위치별 [12, 12, 12].
    assert (s.num_drafts, s.num_draft_tokens, s.num_accepted_tokens) == (12, 36, 36)
    assert s.per_position == [12, 12, 12]
    # 글: acceptance rate 1.00, mean acceptance length = 1 + 36/12 = 4.00, target forward 13번(없이 48번).
    assert s.acceptance_rate == 1.0
    assert s.mean_acceptance_length == 4.0
    assert s.target_forwards() == 13


def test_vllm_metrics_free_request():
    s = stats_from_histogram([34, 1, 0, 3], k=3)
    # vLLM 글의 둘째 요청: 확인 38번, draft 114, 받아들인 10, 위치별 [4, 3, 3].
    assert (s.num_drafts, s.num_draft_tokens, s.num_accepted_tokens) == (38, 114, 10)
    assert s.per_position == [4, 3, 3]
    # 글: acceptance rate 0.088, mean acceptance length 1.26, target forward 39번.
    assert round(s.acceptance_rate, 3) == 0.088
    assert round(s.mean_acceptance_length, 2) == 1.26
    assert s.target_forwards() == 39


def test_run_prints_tables(capsys):
    # run.py가 글의 수락 확률 표, γ 표, prompt lookup 표를 끝까지 내는지 본다.
    run_main([])
    out = capsys.readouterr().out
    assert "α = 0.70" in out
    assert "Speedup이 가장 큰 γ = 6 (2.47배)" in out
    assert "target 호출 5번으로 token 10개, 초안 9개 중 5개 수락(55.6%)" in out


# GPU 기록: Qwen3-0.6B에 n-gram(draft 3개, n-gram 2~4)을 켜고 끈 두 서버. 요청마다 output 256 token.
LOGS = Path(__file__).resolve().parent / "logs"
# client.py는 text 묶음마다 warmup 요청("Hello", output 8 token)을 하나 먼저 보낸다.
WARMUP_DECODE = 7
REQUESTS, OUTPUT = 3, 256


def test_metrics_parser():
    text = (
        "# TYPE vllm:spec_decode_num_drafts_total counter\n"
        'vllm:spec_decode_num_drafts_total{engine="0"} 5.0\n'
        'vllm:spec_decode_num_drafts_created{engine="0"} 1.79e+09\n'
        'vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="1"} 2.0\n'
        'vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="0"} 4.0\n'
    )
    s = stats_from_metrics(text)
    # _created gauge(시각)는 카운터로 읽지 않는다. 위치는 숫자 순서로 놓는다.
    assert (s.num_drafts, s.per_position) == (5, [4, 2])
    # 앞뒤 두 시점의 차이가 그 사이 요청의 몫이다.
    d = stats_delta(s, SpecStats(2, 0, 0, [1]))
    assert (d.num_drafts, d.per_position) == (3, [3, 2])


def _gpu_stats(name: str) -> SpecStats:
    """copy 묶음은 서버를 띄운 뒤 처음이라 그대로, free 묶음은 copy 뒤 값을 뺀다."""
    after_copy = stats_from_metrics((LOGS / "l05-ngram.after-copy.metrics.txt").read_text())
    if name == "copy":
        return after_copy
    after_free = stats_from_metrics((LOGS / "l05-ngram.after-free.metrics.txt").read_text())
    return stats_delta(after_free, after_copy)


@pytest.mark.parametrize(
    ("name", "counters", "per_pos", "rate", "length"),
    [
        # 프롬프트의 코드를 그대로 다시 쓰는 요청: 확인 238번, draft 714개 중 534개 수락.
        ("copy", (238, 714, 534), [189, 177, 168], 0.748, 3.24),
        # 새 이야기를 쓰는 요청: 확인 430번, draft 1290개 중 345개 수락.
        ("free", (430, 1290, 345), [126, 117, 102], 0.267, 1.80),
    ],
)
def test_gpu_counters(name, counters, per_pos, rate, length):
    s = _gpu_stats(name)
    assert (s.num_drafts, s.num_draft_tokens, s.num_accepted_tokens) == counters
    assert s.per_position == per_pos
    # 글과 같은 식: acceptance rate = 받아들인 / 낸, mean acceptance length = 1 + 받아들인 / 확인.
    assert round(s.acceptance_rate, 3) == rate
    assert round(s.mean_acceptance_length, 2) == length
    # 확인 한 번에 받아들인 draft + target의 token 하나가 나오므로 확인 + 받아들인 = decode token.
    # copy는 정확히 같다(3 × 255 + warmup 7 = 772). free가 3개 많은 것은 vLLM scheduler.py가
    # 받아들인 수를 센 뒤에 max_tokens를 넘는 token을 잘라 내기 때문으로 보인다.
    decode = REQUESTS * (OUTPUT - 1) + WARMUP_DECODE
    assert s.num_drafts + s.num_accepted_tokens - decode == (0 if name == "copy" else 3)


def _medians(cfg: str, name: str) -> tuple[float, float]:
    """한 서버의 한 묶음(3번 반복)에서 TPOT과 e2e의 중앙값(ms)."""
    rows = [json.loads(x) for x in (LOGS / f"l05-{cfg}.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["name"] == name]
    assert len(rows) == REQUESTS and all(r["output_tokens"] == OUTPUT for r in rows)
    return statistics.median(r["tpot_ms"] for r in rows), statistics.median(
        r["e2e_ms"] for r in rows
    )


@pytest.mark.parametrize(
    ("cfg", "name", "tpot", "e2e"),
    [
        # n-gram을 끈 서버: 두 prompt 모두 TPOT 2.5 ms 안팎, e2e 640~650 ms.
        ("base", "copy", 2.50, 650),
        ("base", "free", 2.49, 641),
        # 켠 서버: copy는 TPOT 0.86 ms(2.9배 빠름), free는 1.41 ms(1.8배 빠름).
        ("ngram", "copy", 0.86, 231),
        ("ngram", "free", 1.41, 368),
    ],
)
def test_gpu_latency(cfg, name, tpot, e2e):
    t, e = _medians(cfg, name)
    assert round(t, 2) == tpot
    assert round(e) == e2e


@pytest.mark.parametrize(
    ("cfg", "blocks", "activation"),
    [
        # 끈 서버는 lesson 02의 0.35와 같은 856 block이다.
        ("base", 856, 0.52),
        # 켠 서버는 warmup 뒤 잡아 둔 activation 몫이 0.88 GiB로 커져 KV가 792 block으로 줄었다.
        ("ngram", 792, 0.88),
    ],
)
def test_gpu_kv_blocks(cfg, blocks, activation):
    log = (LOGS / f"l05-{cfg}.server-excerpt.log").read_text()
    assert int(re.search(r"Extended KV cache to (\d+) blocks", log).group(1)) == blocks
    peak = re.search(r"([\d.]+) GiB kept for transient activations", log).group(1)
    assert float(peak) == activation
    # 켠 서버만 speculative_config가 있고, 글과 같은 draft 3개, n-gram 2~4다.
    spec = "'num_speculative_tokens': 3, 'prompt_lookup_min': 2, 'prompt_lookup_max': 4"
    assert (spec in log) == (cfg == "ngram")


def test_solutions_check(capsys):
    # 과제 답(solutions/answers.md)의 숫자가 코드와 어긋나지 않는지 본다.
    check_main()
    assert "모두 맞다" in capsys.readouterr().out
