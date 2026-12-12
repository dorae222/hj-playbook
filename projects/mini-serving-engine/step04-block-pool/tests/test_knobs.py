"""chunked prefill, long_prefill_token_threshold, max_num_seqs를 바꿨을 때 글의 값과 맞춰 본다.

글: "vLLM scheduler는 한 step에 token을 어떻게 나눌까? (scheduler.py의 schedule 읽기)"
"""

from mini_engine import EngineConfig, EngineCore, Request
from mini_engine.scenarios import make_example_core, make_prompt_ids, run_steps


def test_chunked_prefill_off_stops_at_c():
    core = make_example_core(enable_chunked_prefill=False)
    (step1,) = run_steps(core, 1)
    # 글: chunked prefill을 끄면 step 1에 A, B만 하나씩 받는다.
    assert step1.num_scheduled_tokens == {"A": 1, "B": 1}
    # 글: C가 원하는 10이 남은 6보다 커서 멈추고, 그 뒤의 D(3 token)도 보지 않는다. budget 6이 남는다.
    assert 8 - sum(step1.num_scheduled_tokens.values()) == 6
    assert [r.request_id for r in core.scheduler.waiting] == ["C", "D"]


def test_threshold_4():
    records = run_steps(make_example_core(threshold=4), 3)
    plans = [r.num_scheduled_tokens for r in records]
    # 글의 threshold 4 예: C가 4개로 묶여 D가 step 1부터 2개를 받는다.
    assert plans[0] == {"A": 1, "B": 1, "C": 4, "D": 2}
    assert plans[1] == {"A": 1, "B": 1, "C": 4, "D": 1}
    assert plans[2] == {"A": 1, "B": 1, "C": 2, "D": 1}
    first = {n: next(r.step for r in records if r.new_token_ids.get(n)) for n in "CD"}
    # 글: D가 step 2에 먼저 첫 token을 내고, C는 step 3에 낸다. threshold 0일 때(C 2, D 3)와 순서가 바뀐다.
    assert first == {"C": 3, "D": 2}


def test_threshold_ignored_for_single_request():
    core = EngineCore(EngineConfig(max_num_batched_tokens=8, long_prefill_token_threshold=4))
    core.add_request(Request("solo", make_prompt_ids(10), 1))
    # 요청이 하나뿐이면 상한을 쓰지 않는다(vLLM `_effective_long_prefill_threshold`). 8개를 다 받는다.
    assert core.scheduler.effective_long_prefill_threshold() == 0
    (step1,) = run_steps(core, 1)
    assert step1.num_scheduled_tokens == {"solo": 8}


def test_max_num_seqs_limits_running():
    core = EngineCore(EngineConfig(max_num_batched_tokens=64, max_num_seqs=2))
    for name in "PQR":
        core.add_request(Request(name, make_prompt_ids(3), 4))
    (step1,) = run_steps(core, 1)
    # running 목록이 max_num_seqs(2)에 닿으면 budget이 남아도 R을 받지 않는다.
    assert list(step1.num_scheduled_tokens) == ["P", "Q"]
    assert [r.request_id for r in core.scheduler.waiting] == ["R"]
