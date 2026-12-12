"""글 「Agent가 스스로 채점하면 왜 제자리를 맴돌까?」의 median 예제 숫자."""

from __future__ import annotations

from mini_agent.gates import FIXES, TESTS, passes, run_loop, self_gate, start
from mini_agent.gates import test_gate as by_tests  # test_ 이름이면 pytest가 테스트로 모은다


def test_start_and_fix_pass_counts():
    # 시작 2/4, 수정안 여섯 개는 3, 4, 4, 3, 2, 2.
    assert passes(start) == 2
    assert [passes(fn) for fn, _ in FIXES] == [3, 4, 4, 3, 2, 2]


def test_fix_outputs_match_post():
    # 글의 "결과" 줄. 2.5와 1.0은 평균(/), 2는 정수 나눗셈(//), 5는 set으로 [1, 9]가 된 결과다.
    inputs = [list(xs) for xs, _ in TESTS]
    assert [start(xs) for xs in inputs] == [1, 3, 5, 1]
    outs = [[fn(list(xs)) for xs in inputs] for fn, _ in FIXES]
    assert outs == [
        [2, 3, 5, 1],
        [2, 2.5, 5, 1.0],
        [2, 2.5, 5, 1.0],
        [2, 2, 5, 1],
        [2, 2, 5, 5],
        [2, 2, 5, 5],
    ]


def test_self_gate_accepts_all_and_ends_at_2():
    # 자기 판정 gate: 여섯 개를 모두 받는다. 그중 나아지지 않은 것 4개. 최고 4/4, 끝 2/4.
    cycles = run_loop(self_gate)
    assert all(c.accepted for c in cycles)
    assert [c.deployed for c in cycles] == [3, 4, 4, 3, 2, 2]
    assert [c.delta for c in cycles] == [1, 1, 0, -1, -1, 0]
    assert sum(c.delta <= 0 for c in cycles) == 4
    assert max(c.deployed for c in cycles) == 4 and cycles[-1].deployed == 2


def test_test_gate_keeps_4():
    # test gate: cycle 1, 2만 받는다. 거절한 수정안의 변화는 배포된 4/4에 견준 값이다.
    cycles = run_loop(by_tests)
    assert [c.accepted for c in cycles] == [True, True, False, False, False, False]
    assert [c.delta for c in cycles] == [1, 1, 0, -1, -2, -2]
    assert [c.deployed for c in cycles] == [3, 4, 4, 4, 4, 4]


def test_stop_at_k():
    # 글의 "값 바꾸기": cycle k에서 멈추면 자기 판정은 3,4,4,3,2,2, test gate는 3,4,4,4,4,4.
    self_end = [run_loop(self_gate, FIXES[:k])[-1].deployed for k in range(1, 7)]
    test_end = [run_loop(by_tests, FIXES[:k])[-1].deployed for k in range(1, 7)]
    assert self_end == [3, 4, 4, 3, 2, 2]
    assert test_end == [3, 4, 4, 4, 4, 4]
