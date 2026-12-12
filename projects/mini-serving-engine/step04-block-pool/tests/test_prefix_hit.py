"""앞 단계의 선점 예제에 prefix cache hit이 더해지면 step 6이 어떻게 바뀌는지 본다.

글: "KV cache가 모자라면 scheduler는 누구를 내보낼까? (선점과 재계산)"
글의 말: 돌려받은 block이 다른 요청에게 넘어가지 않고 남아 있는지가 재계산의 양을 바꾼다.
글은 block을 null block 없이 센다. 여기서는 null block 하나를 더해 같은 수의 block을 요청에게 준다.
"""

import numpy as np
import pytest

from mini_engine.request import Request
from mini_engine.scenarios import (
    make_pool_example_core,
    make_preempt_example_core,
    output_steps,
    pool_example_prompts,
    run_steps,
    split_text,
)


@pytest.mark.parametrize(
    ("num_blocks", "step6", "hits"),
    [
        # block 8개: C가 자기 block 8 token을 다시 찾고 5개만 계산한다. D는 아직 들어오지 못한다.
        (8, "B1 C5", {"C": 8}),
        # block 9개: C는 12 token을 찾고 1개만, D는 하나도 찾지 못해 5개를 계산한다.
        (9, "B1 C1 D5", {"C": 12, "D": 0}),
        # block 10개: D가 돌려준 block 7번을 C가 가져가 D는 하나도 찾지 못한다. 앞 단계와 같다.
        (10, "B1 C1 D5", {"D": 0}),
        # block 11개: D가 돌려준 block이 남아 있어 token 4개를 찾고 1개만 계산한다.
        (11, "B1 C1 D1", {"D": 4}),
        # block 12개: 선점이 없다.
        (12, "B1 C1 D1", {}),
    ],
)
def test_step6_with_prefix_hit(num_blocks, step6, hits):
    recs = run_steps(make_preempt_example_core(num_blocks), 6)
    assert split_text(recs[5]) == step6
    assert recs[5].prefix_hits == hits


def test_d_recomputes_nothing_with_eleven_blocks():
    core = make_preempt_example_core(11)
    recs = run_steps(core, 6)
    # 선점은 앞 단계와 같다: D가 스스로 나가고 token 4개를 버린다.
    assert recs[4].preemptions == [("D", "D")]
    assert core.scheduler.stats.num_discarded_tokens == 4
    # 글: 돌려준 block이 남아 있으면 다시 계산할 token이 없다. 마지막 token 하나만 새로 계산한다.
    assert core.scheduler.stats.num_recomputed_tokens == 0
    assert recs[5].positions["D"] == (4, 4)
    # D의 셋째 출력은 그래도 step 6이다. step 5에 나갔기 때문이다.
    assert output_steps(core.history, "D") == {1: 3, 2: 4, 3: 6}


def test_caching_off_is_previous_step():
    core = make_preempt_example_core(11, enable_prefix_caching=False)
    recs = run_steps(core, 6)
    # prefix caching을 끄면 앞 단계처럼 D가 5개를 다시 계산한다.
    assert split_text(recs[5]) == "B1 C1 D5"
    assert core.scheduler.stats.num_recomputed_tokens == 4


def _run_pool(enable: bool, max_tokens: int = 3) -> tuple[list, np.ndarray, np.ndarray]:
    """A, C, B를 차례로 돌린다. (출력 기록, B가 들어온 step 직후의 B의 Key, Value)."""
    core = make_pool_example_core(enable_prefix_caching=enable)
    prompts = pool_example_prompts()
    for name in ("A", "C"):
        core.add_request(Request(name, prompts[name], max_tokens))
        core.run_until_done()
    core.add_request(Request("B", prompts["B"], max_tokens))
    core.step()
    key, value = core.model_runner.read_kv("B")
    core.run_until_done()
    return [r.new_token_ids for r in core.history], key, value


def test_hit_gives_same_tokens_and_kv():
    on, k_on, v_on = _run_pool(True)
    off, k_off, v_off = _run_pool(False)
    # hit한 block의 Key·Value는 A가 같은 token으로 적은 것이라, 계산한 것과 같다.
    assert k_on.shape == k_off.shape == (14, 16)
    assert np.allclose(k_on, k_off, atol=1e-5)
    assert np.allclose(v_on, v_off, atol=1e-5)
    # 그래서 나오는 token도 같다. 다른 것은 계산한 token 수(10 대 14)뿐이다.
    assert on == off
