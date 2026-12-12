"""글의 radix tree 예제(KV cache 자리 30 token, page 크기 1)를 engine으로 돌려 출력과 맞춘다.

글: "SGLang의 radix tree는 prefix를 어떻게 찾고 지울까? (radix_cache.py 읽기)"
요청: A = S1~S8 + 2, B = S1~S8 + 6, C = 겹치지 않는 22, D = X1~X4 + S5~S8 + 2, E = S1~S8 + 3 token.
"""

from mini_engine.radix_scenarios import (
    bound_demo,
    lock_demo,
    order_traces,
    probe_d,
    span,
)


def evicted(trace) -> list[tuple[str, int]]:
    """기록에서 지운 leaf를 (표기, token 수)로."""
    return [(span(e.key), len(e.key)) for e in trace.evicted]


def test_order_abce_a_and_b():
    a, b, _, _ = order_traces("ABCE")
    # 글: A가 끝나면 tree에는 A의 token 10개가 든 leaf 하나. 빈자리 20.
    assert (a.hit, a.tree_size, a.free_after) == (0, 10, 20)
    assert a.tree_lines == ["[S1~A2] 10 token, leaf"]
    # 글: B는 system prompt까지 같아 8 token을 hit한다. 상한은 13.
    assert (b.bound, b.hit, b.computed) == (13, 8, 6)
    # 글: A의 node를 갈라지는 곳에서 둘로 나눈다. [S1~A2] → [S1~S8] 아래 [A1 A2].
    assert [(span(s.before), span(s.head), span(s.tail)) for s in b.splits] == [
        ("S1~A2", "S1~S8", "A1 A2")
    ]
    # 글: B가 끝난 뒤 tree에는 16 token. 출력: 빈자리 14.
    assert (b.tree_size, b.free_after) == (16, 14)
    assert b.tree_lines == [
        "[S1~S8] 8 token",
        "  [A1 A2] 2 token, leaf",
        "  [B1~B6] 6 token, leaf",
    ]


def test_order_abce_c_evicts_a_then_b_tails():
    c = order_traces("ABCE")[2]
    # 글: C는 hit이 없으므로 8 token이 모자란다(빈자리 14, 22 token).
    assert (c.hit, c.free_before, c.short) == (0, 14, 8)
    # 글: A의 끝 2 token이 먼저 지워지고, 그다음 B의 끝 6 token이 지워진다.
    assert evicted(c) == [("A1 A2", 2), ("B1~B6", 6)]
    # 글: system prompt node는 leaf가 됐어도 남는다. 출력: tree 30, 빈자리 0.
    assert c.tree_lines == ["[S1~S8] 8 token, leaf", "[C1~C22] 22 token, leaf"]
    assert (c.tree_size, c.free_after) == (30, 0)


def test_order_abce_e_locks_prefix_and_evicts_c():
    e = order_traces("ABCE")[3]
    # 글: 11 token 요청 E가 C 뒤에 와도 8 token을 hit한다. KV cache가 꽉 차 3 token이 모자란다.
    assert (e.hit, e.computed, e.free_before, e.short) == (8, 3, 0, 3)
    # 글: system prompt node는 E가 잠가 두었으므로 C의 22 token이 통째로 지워진다.
    assert evicted(e) == [("C1~C22", 22)]
    # 출력: E 끝, tree에 든 token 11개, 빈자리 19.
    assert (e.tree_size, e.free_after) == (11, 19)
    assert e.tree_lines == ["[S1~S8] 8 token", "  [E1 E2 E3] 3 token, leaf"]


def test_order_acb_drops_whole_a_leaf():
    a, c, b = order_traces("ACB")
    assert a.tree_lines == ["[S1~A2] 10 token, leaf"]
    # 글: C를 위해 2 token만 모자라도 이 leaf의 10 token이 통째로 지워진다.
    assert (c.short, evicted(c)) == (2, [("S1~A2", 10)])
    # 출력: C 끝, tree 22, 빈자리 8.
    assert (c.tree_size, c.free_after) == (22, 8)
    # 글: 그 뒤에 온 B는 hit이 0이라 14 token을 모두 계산한다. 6 token이 모자라 [C1~C22]를 지운다.
    assert (b.hit, b.computed, b.short) == (0, 14, 6)
    assert evicted(b) == [("C1~C22", 22)]
    # 출력: B 끝, tree 14, 빈자리 16.
    assert (b.tree_size, b.free_after, b.tree_lines) == (14, 16, ["[S1~B6] 14 token, leaf"])


def test_order_changes_hit_of_b():
    # 글의 결론: B가 C보다 먼저 오면 8 token을 hit하고, C 뒤에 오면 hit은 0이다.
    assert order_traces("ABCE")[1].hit == 8
    assert order_traces("ACB")[2].hit == 0


def test_d_has_no_path_from_root():
    d = probe_d()
    # 글: root에는 D의 첫 token으로 시작하는 자식이 없으므로 hit은 0이다. 출력: X1, root 자식 S1.
    assert (d.first_token, d.root_children, d.hit) == ("X1", ["S1"], 0)


def test_running_request_lock():
    r = lock_demo()
    # 출력: B 실행 중, hit 8 token, 잠근 node [S1~S8] lock_ref 1. 지울 수 있는 leaf는 [A1 A2]뿐.
    assert (r.hit, r.locked, r.lock_ref, r.evictable) == (8, "S1~S8", 1, ["A1 A2"])
    # 출력: 5 token을 지우려 했지만 지운 token 2개.
    assert (r.requested, [len(e.key) for e in r.evicted]) == (5, [2])
    # 남은 tree: [S1~S8] 8 token, leaf, lock_ref 1.
    assert r.tree_lines == ["[S1~S8] 8 token, leaf, lock_ref 1"]


def test_bound_is_num_tokens_minus_one():
    b = bound_demo()
    # 글: tree에 B가 통째로 있을 때 같은 B를 다시 보내면 상한이 13이다.
    assert (b.num_tokens, b.bound) == (14, 13)
    # 글: B의 끝 node를 마지막 token 앞에서 나누고 13 token만 hit하며, 마지막 token 하나는 다시 계산한다.
    assert [(span(s.before), span(s.head), span(s.tail)) for s in b.splits] == [
        ("B1~B6", "B1~B5", "B6")
    ]
    assert (b.hit, b.computed) == (13, 1)
