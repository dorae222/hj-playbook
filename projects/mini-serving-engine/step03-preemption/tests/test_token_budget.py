"""prompt 길이와 token budget을 바꿀 때 step이 어떻게 나뉘는지 글의 표와 맞춰 본다.

글: "vLLM에서 요청 하나는 어느 함수들을 지날까? (API server에서 model runner까지)"
규칙: 이번에 계산할 token 수 = min(쌓인 token 수 - 계산을 마친 token 수, token budget).
"""

import pytest

from mini_engine.scenarios import first_token_step, scheduled_counts, trace_single_request


@pytest.mark.parametrize(
    ("prompt_len", "counts", "first"),
    [
        # 글의 표(budget 2048, max_tokens 3): prompt가 budget과 같으면 한 step에 다 들어간다.
        (2048, [2048, 1, 1], 1),
        # 한 token만 넘쳐도 prompt를 두 step에 나누고 첫 token은 step 2에 나온다.
        (2049, [2048, 1, 1, 1], 2),
        # 5000 token이면 2048, 2048, 904로 나누고 첫 token은 step 3에 나온다.
        (5000, [2048, 2048, 904, 1, 1], 3),
    ],
)
def test_prompt_length_vs_budget_2048(prompt_len, counts, first):
    records = trace_single_request(prompt_len=prompt_len, max_tokens=3, budget=2048)
    # 글의 "prompt 길이를 바꾸면" 표의 step별 계산 token 수.
    assert scheduled_counts(records) == counts
    # 같은 표의 "첫 token이 나온 step".
    assert first_token_step(records) == first


def test_budget_512_needs_ten_chunks():
    records = trace_single_request(prompt_len=5000, max_tokens=3, budget=512)
    counts = scheduled_counts(records)
    # 글의 "token budget을 바꾸면" 표: budget 512이면 5000 token prompt를 10조각으로 나눈다.
    # 512 × 9 = 4608, 마지막 조각 392.
    assert counts[:10] == [512] * 9 + [392]
    # 첫 token은 열 번째 step에 나온다.
    assert first_token_step(records) == 10


@pytest.mark.parametrize("budget", [8192, 16384])
def test_large_budget_takes_prompt_at_once(budget):
    records = trace_single_request(prompt_len=5000, max_tokens=3, budget=budget)
    # 글의 표: budget이 prompt보다 크면 [5000, 1, 1]. 첫 token은 step 1.
    assert scheduled_counts(records) == [5000, 1, 1]
    assert first_token_step(records) == 1


def test_chunked_prefill_gives_same_tokens():
    chunked = trace_single_request(prompt_len=5000, max_tokens=3, budget=2048)
    whole = trace_single_request(prompt_len=5000, max_tokens=3, budget=8192)
    # 성질: prompt를 나눠 계산해도 KV cache에 같은 Key·Value가 적히므로 나오는 token이 같다.
    out_chunked = [t for r in chunked for t in r.new_token_ids["req-0"]]
    out_whole = [t for r in whole for t in r.new_token_ids["req-0"]]
    assert out_chunked == out_whole


def test_budget_is_never_exceeded():
    records = trace_single_request(prompt_len=5000, max_tokens=3, budget=2048)
    # 불변식: 한 step에 계산하는 token 수의 합은 budget 이하다. hidden states의 행 수가 그 합이다.
    assert all(r.hidden_shape[0] <= 2048 for r in records)
