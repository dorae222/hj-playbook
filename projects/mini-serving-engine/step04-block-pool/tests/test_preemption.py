"""block 10개에 요청 넷인 글의 선점 예제가 글의 표와 같은지 본다.

글: "KV cache가 모자라면 scheduler는 누구를 내보낼까? (선점과 재계산)"
예제: budget 8, block 하나에 token 4개, block 10개(token 40개 자리). running A, B는 decode 중,
waiting C(prompt 10), D(prompt 3). A는 출력 6개를 내는 step 5에 끝난다.

이 단계는 prefix caching이 켜져 있다. block 10개에서는 D가 돌려준 block을 C가 가져가므로 step 6까지
앞 단계와 같다. block 수에 따라 step 6이 달라지는 것은 test_prefix_hit.py가 본다.
"""

import numpy as np
import pytest

from mini_engine.request import RequestStatus
from mini_engine.scenarios import (
    block_map,
    kv_tokens_after,
    make_preempt_example_core,
    output_steps,
    run_steps,
    split_text,
)


@pytest.fixture
def ten_blocks():
    """block 10개 예제를 6 step 돌린 engine core와 그 기록."""
    core = make_preempt_example_core(10)
    return core, run_steps(core, 6)


def test_splits_until_step6(ten_blocks):
    _, recs = ten_blocks
    # 글의 표 "나눔" 열: step 1~4는 앞 글과 같고, step 5에 D가 빠지고, step 6에 D가 5개를 다시 계산한다.
    expected = ["A1 B1 C6", "A1 B1 C4 D2", "A1 B1 C1 D1", "A1 B1 C1 D1", "A1 B1 C1", "B1 C1 D5"]
    assert [split_text(r) for r in recs] == expected


def test_kv_tokens_and_free_blocks(ten_blocks):
    _, recs = ten_blocks
    # 글: KV cache에 든 token 16, 24, 28, 32. step 4 뒤 40칸 가운데 32개가 차고 8개가 빈다.
    # step 5 뒤에는 A가 끝나고 D가 나가 B 9 + C 13 = 22, step 6 뒤에는 D 5가 더해져 29.
    assert [kv_tokens_after(r) for r in recs] == [16, 24, 28, 32, 22, 29]
    # 글의 "free" 열: 빈 block 4, 2, 2, 2, 3, 1.
    assert [r.num_free_blocks for r in recs] == [4, 2, 2, 2, 3, 1]


def test_block_maps(ten_blocks):
    _, recs = ten_blocks
    # 글의 그림: step 4 뒤 A 2개, B 2개, C 3개, D 1개, 빈 2개.
    assert block_map(recs[3], 10) == "ABABCCCD.."
    # step 5 뒤: A·B가 빈 2개를 가져가고 D의 block(7번)이 C에게 넘어간다. A가 끝나 3개가 빈다.
    assert block_map(recs[4], 10) == ".B.BCCCC.B"
    # step 6 뒤: 다시 들어온 D가 빈 block 2개를 받는다.
    assert block_map(recs[5], 10) == ".BDBCCCCDB"


def test_victim_is_running_tail(ten_blocks):
    core, recs = ten_blocks
    # 글: C 차례에 빈 block이 없어 running 목록 맨 뒤의 D를 꺼낸다. 곧 끝날 A는 보지 않는다.
    assert recs[4].preemptions == [("C", "D")]
    # 선점은 이 한 번뿐이다.
    assert [r.preemptions for r in recs if r.preemptions] == [[("C", "D")]]
    # 글: 선점된 D는 KV cache token 4개를 버렸다.
    assert core.scheduler.stats.num_discarded_tokens == 4


def test_no_waiting_admission_on_preemption_step():
    core = make_preempt_example_core(10)
    run_steps(core, 4)
    (r5,) = run_steps(core, 1)
    # 글: 선점이 하나라도 있으면 그 step에는 waiting 요청을 보지 않는다. budget이 5 남아도 D는 들어오지 않는다.
    assert sum(r5.num_scheduled_tokens.values()) == 3
    # 글: D는 계산한 token 수가 0이 되어 waiting 맨 앞에 선다.
    d = core.scheduler.requests["D"]
    assert [q.request_id for q in core.scheduler.waiting] == ["D"]
    assert (d.status, d.num_computed_tokens, d.num_preemptions) == (RequestStatus.PREEMPTED, 0, 1)
    # 글: D는 이미 낸 출력 token 2개를 그대로 들고 있다. 다시 계산할 token은 prompt 3 + 출력 2 = 5.
    assert d.num_output_tokens == 2
    assert d.num_tokens_to_compute == 5


def test_recompute_counts(ten_blocks):
    core, recs = ten_blocks
    # 글: step 6에 D는 token 5개를 처음부터 다시 계산한다. 위치 0부터 4까지다.
    assert recs[5].positions["D"] == (0, 4)
    # 그 가운데 선점 전에 이미 KV cache에 적었던 위치는 4개(prompt 3 + 첫 출력 1)다.
    assert core.scheduler.stats.num_recomputed_tokens == 4


def test_d_output_steps_with_and_without_preemption():
    core10 = make_preempt_example_core(10)
    core12 = make_preempt_example_core(12)
    # 글: 선점되면 D의 셋째 출력 token은 step 6, 선점이 없으면(block 12개) step 5.
    assert output_steps(run_steps(core10, 6), "D") == {1: 3, 2: 4, 3: 6}
    assert output_steps(run_steps(core12, 6), "D") == {1: 3, 2: 4, 3: 5, 4: 6}


def test_twelve_blocks_has_no_preemption():
    core = make_preempt_example_core(12)
    recs = run_steps(core, 6)
    # 글의 비교: block 12개면 step 5에 넷 모두 1 token씩 받고 선점이 없다.
    assert split_text(recs[4]) == "A1 B1 C1 D1"
    assert block_map(recs[4], 12) == ".B.BCCCD.BCD"
    assert core.scheduler.stats.num_preemptions == 0


def test_recompute_gives_same_tokens_and_kv():
    core10 = make_preempt_example_core(10)
    core12 = make_preempt_example_core(12)
    run_steps(core10, 6)
    run_steps(core12, 6)
    # step 6 뒤 D가 다시 적은 KV cache는 선점이 없던 쪽과 같다. 다른 block에 적혔어도 위치 순서로 모으면 같다.
    k10, v10 = core10.model_runner.read_kv("D")  # (5, 16) 둘
    k12, v12 = core12.model_runner.read_kv("D")  # (6, 16) 둘
    assert len(k10) == 5
    # 5행을 한 번에 곱한 값과 1행씩 곱한 값은 float32 반올림이 조금 달라 1e-5까지 같으면 같다고 본다.
    assert np.allclose(k10, k12[:5], atol=1e-5) and np.allclose(v10, v12[:5], atol=1e-5)
    # 두 step을 더 돌려 D의 출력 token 5개를 비교한다. 재계산이 답을 바꾸지 않는다.
    # (block 10개 쪽은 step 9에 D가 다시 선점되므로 step 8까지만 본다.)
    run_steps(core10, 2)
    run_steps(core12, 2)
    d10 = [t for r in core10.history for t in r.new_token_ids.get("D", [])]
    d12 = [t for r in core12.history for t in r.new_token_ids.get("D", [])]
    assert len(d10) == 5
    assert d10 == d12[:5]


@pytest.mark.parametrize(
    ("num_blocks", "preemptions", "discarded", "step5"),
    [
        # 글의 block 수 표, step 5 열. block 8개: A가 D를, B가 C를 꺼낸다. 버린 KV token 4 + 12 = 16.
        (8, [("A", "D"), ("B", "C")], 16, "A1 B1"),
        # block 9개: B가 D를 꺼내고, C는 자기 자신을 꺼낸다(맨 뒤가 자신).
        (9, [("B", "D"), ("C", "C")], 16, "A1 B1"),
        # block 10개: C가 D를 꺼낸다.
        (10, [("C", "D")], 4, "A1 B1 C1"),
        # block 11개: C까지 빈 block을 받고, D 차례에 D가 스스로 나간다.
        (11, [("D", "D")], 4, "A1 B1 C1"),
        # block 12개: 선점이 없다.
        (12, [], 0, "A1 B1 C1 D1"),
    ],
)
def test_block_count_table(num_blocks, preemptions, discarded, step5):
    core = make_preempt_example_core(num_blocks)
    recs = run_steps(core, 5)
    # 글의 "선점(누가 요청 → 누구를)" 열. 모두 step 5에 처음 일어난다.
    assert recs[4].preemptions == preemptions
    assert [r.preemptions for r in recs[:4]] == [[]] * 4
    # 글의 "버린 KV token" 열.
    assert core.scheduler.stats.num_discarded_tokens == discarded
    # 글의 "step 5 나눔" 열.
    assert split_text(recs[4]) == step5
