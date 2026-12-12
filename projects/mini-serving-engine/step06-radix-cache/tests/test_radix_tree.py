"""radix tree의 기본 동작을 작은 예로 본다: 첫 token으로 자식 고르기, node 나누기, LRU leaf 지우기, 잠금.

글: "SGLang의 radix tree는 prefix를 어떻게 찾고 지울까? (radix_cache.py 읽기)"
"""

from mini_engine.radix_cache import (
    RadixCache,
    SlotAllocator,
    child_key,
    match_len,
    page_aligned_len,
)


def make_tree(num_slots: int = 30, page_size: int = 1) -> RadixCache:
    """자리 num_slots개짜리 tree."""
    return RadixCache(SlotAllocator(num_slots // page_size, page_size), page_size)


def put(tree: RadixCache, tokens: list[int]) -> int:
    """tokens만큼 자리를 받아 tree에 넣는다. 이미 있던 prefix 길이를 돌려준다."""
    slots = tree.allocator.alloc(len(tokens))
    assert slots is not None
    return tree.insert(tokens, slots)


def test_child_key_uses_first_token_or_page():
    # 글의 말: node.children은 자식의 첫 token을 key로 하는 dict다.
    assert child_key([7, 8, 9], 1) == 7
    # page 크기가 1보다 크면 첫 page 전체가 key다(child_key_at).
    assert child_key([7, 8, 9, 10], 2) == (7, 8)
    # 글의 말: extra key가 있는 요청은 자식을 고르는 key에 그 값이 함께 묶인다.
    assert child_key([7], 1, "lora-a") == ("lora-a", 7)


def test_match_len_rounds_down_to_page():
    # 글의 말: page 크기가 4이면 hit도 4의 배수로 내려 맞춘다. 같은 token 6개 → 4.
    assert match_len([1, 2, 3, 4, 5, 6, 9], [1, 2, 3, 4, 5, 6, 7], 4) == 4
    # page 1이면 같은 만큼 그대로.
    assert match_len([1, 2, 3, 4, 5, 6, 9], [1, 2, 3, 4, 5, 6, 7], 1) == 6
    # 341 token을 page 64로 맞추면 320(글의 표).
    assert page_aligned_len(341, 64) == 320


def test_match_splits_node_and_returns_slots():
    tree = make_tree()
    put(tree, [1, 2, 3, 4, 5])
    m = tree.match_prefix([1, 2, 3, 9])
    # 글의 말: 자식의 중간에서 갈라지면 _split_node로 그 node를 나누고 멈춘다. 지나온 value가 hit이다.
    assert (m.prefix_len, m.slots) == (3, [1, 2, 3])
    assert tree.lines() == ["[[1, 2, 3]] 3 token", "  [[4, 5]] 2 token, leaf"]
    # 글의 말: KV를 새로 만들지 않고 index 목록만 둘로 자른다. tree의 token 수는 그대로다.
    assert tree.total_size() == 5 and tree.allocator.available_size() == 25


def test_no_child_for_first_token_means_no_hit():
    tree = make_tree()
    put(tree, [1, 2, 3, 4])
    # 글의 말: root에 첫 token으로 시작하는 자식이 없으면 한 단계도 내려가지 못한다. 뒤가 같아도 hit 0.
    assert tree.match_prefix([9, 2, 3, 4]).prefix_len == 0


def test_insert_returns_existing_prefix_len():
    tree = make_tree()
    assert put(tree, [1, 2, 3, 4]) == 0
    # 둘째 요청은 앞 2 token이 이미 있다. 부르는 쪽은 그 구간의 자기 자리를 중복이라 돌려준다.
    assert put(tree, [1, 2, 7, 8, 9]) == 2


def test_evict_whole_leaf_lru_first():
    tree = make_tree()
    put(tree, [1, 2, 3, 4, 5])
    tree.match_prefix([1, 2, 3, 6])  # [1 2 3] 아래 [4 5]로 나뉜다
    put(tree, [1, 2, 3, 6, 7, 8])  # [6 7 8] leaf가 더 늦게 쓰였다
    evicted = tree.evict(1)
    # 글의 말: 꺼낸 leaf는 필요한 만큼만 자르지 않고 통째로 지운다. 1 token이 필요해도 2 token leaf 전체.
    assert evicted == 2
    # 글의 말: 가장 오래 쓰지 않은 leaf부터. [4 5]가 [6 7 8]보다 먼저 쓰였다.
    assert [e.key for e in tree.evict_log] == [[4, 5]]


def test_parent_becomes_candidate_after_children_gone():
    tree = make_tree()
    put(tree, [1, 2, 3, 4, 5])
    tree.match_prefix([1, 2, 3, 6])
    # 글의 말: 지운 leaf의 부모가 자식이 없어지면 그 부모도 후보에 들어간다. 5 token을 모두 지운다.
    assert tree.evict(5) == 5
    assert tree.total_size() == 0 and tree.allocator.available_size() == 30


def test_locked_node_is_not_evicted():
    tree = make_tree()
    put(tree, [1, 2, 3, 4, 5])
    node = tree.match_prefix([1, 2, 3, 9]).last_node
    tree.inc_lock_ref(node)
    # 글의 말: lock_ref가 0보다 큰 node는 leaf여도 후보에 들지 않는다. [4 5] 2 token만 지운다.
    assert tree.evict(5) == 2
    assert (tree.evictable_size, tree.protected_size) == (0, 3)
    # 요청이 끝나 잠금을 풀면 다시 지울 수 있다.
    tree.dec_lock_ref(node)
    assert tree.evict(5) == 3


def test_page_size_splits_on_page_boundary():
    tree = make_tree(32, 4)
    put(tree, list(range(1, 13)))  # 12 token = 3 page
    m = tree.match_prefix([1, 2, 3, 4, 5, 6, 99, 100])
    # 글의 말: page 크기가 4이면 node는 4 token 단위로 나뉘고 hit도 4의 배수로 내려 맞춘다. 6 → 4.
    assert m.prefix_len == 4
    assert tree.lines() == [
        "[[1, 2, 3, 4]] 4 token",
        "  [[5, 6, 7, 8, 9, 10, 11, 12]] 8 token, leaf",
    ]
