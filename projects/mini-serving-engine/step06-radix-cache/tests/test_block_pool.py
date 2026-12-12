"""block pool과 KVCacheManager가 block을 꺼내 주고 돌려받는 규칙을 본다.

글: "vLLM은 KV cache block을 어떻게 나눠 주고 돌려받을까? (kv_cache_manager와 block_pool)"
글의 예제는 block 8개(0번은 null block), block 하나에 token 4개다.
"""

import pytest

from mini_engine.block_pool import NULL_BLOCK_ID, BlockPool, FreeKVCacheBlockQueue, KVCacheBlock
from mini_engine.kv_cache_manager import KVCacheManager, cdiv
from mini_engine.kv_cache_utils import block_hashes_for, hash_block_tokens
from mini_engine.request import Request


def _req(name: str, token_ids: range | list[int]) -> Request:
    """prompt가 token_ids인 요청."""
    return Request(name, list(token_ids), max_tokens=8)


def test_cdiv_is_blocks_needed():
    # 글: A는 token 10개라 block 3개, B는 14개라 4개, C는 22개라 6개가 필요하다.
    assert [cdiv(n, 4) for n in (10, 14, 22)] == [3, 4, 6]


def test_null_block_is_taken_out_first():
    pool = BlockPool(8)
    # 글: block 0은 null block이라 처음에 줄에서 꺼내 둔다. 줄에는 1~7이 선다.
    assert pool.null_block.block_id == NULL_BLOCK_ID
    assert pool.free_block_queue.block_ids() == [1, 2, 3, 4, 5, 6, 7]
    assert pool.get_num_free_blocks() == 7


def test_queue_pops_front_and_puts_front_or_back():
    blocks = [KVCacheBlock(i) for i in range(5)]
    q = FreeKVCacheBlockQueue(blocks)
    # 글: 새 block은 줄의 앞에서 꺼낸다.
    assert [b.block_id for b in q.popleft_n(2)] == [0, 1]
    # 글: hash가 없는 block은 줄 앞에, 있는 block은 줄 뒤에 붙인다. 넘긴 순서는 그대로 둔다.
    q.prepend_n([blocks[1], blocks[0]])
    assert q.block_ids() == [1, 0, 2, 3, 4]
    q.remove(blocks[3])
    q.append_n([blocks[3]])
    assert q.block_ids() == [1, 0, 2, 4, 3]
    # 줄에 있는 것보다 많이 꺼내려 하면 실패한다. 실제: popleft_n이 assert로 막는다.
    with pytest.raises(ValueError):
        q.popleft_n(6)


def test_free_puts_hashed_last_and_unhashed_first():
    pool = BlockPool(8)
    blocks = pool.get_new_blocks(3)
    # block 1, 2는 꽉 차서 hash가 있고 block 3은 덜 찼다. 글의 A와 같다.
    pool.cache_full_blocks(blocks[:2], [11, 12])
    # 끝 block부터 넘긴다: 3, 2, 1. hash 없는 3은 앞에, 2와 1은 이 순서로 뒤에 붙는다.
    pool.free_blocks(list(reversed(blocks)))
    # 글의 "A 끝" 줄: [3, 4, 5, 6, 7, 2, 1].
    assert pool.free_block_queue.block_ids() == [3, 4, 5, 6, 7, 2, 1]
    # 돌려줘도 hash 표에는 남는다. 그래서 다음 요청이 찾을 수 있다.
    assert pool.cached_block_ids() == [1, 2]


def test_popping_hashed_block_evicts_it():
    pool = BlockPool(4)
    blocks = pool.get_new_blocks(3)
    pool.cache_full_blocks(blocks, [11, 12, 13])
    pool.free_blocks(blocks)
    # 줄은 [1, 2, 3]이고 모두 hash가 있다. 앞의 1을 꺼내면 hash를 지운다(eviction).
    (b,) = pool.get_new_blocks(1)
    assert (b.block_id, b.block_hash, b.ref_cnt) == (1, None, 1)
    assert pool.get_cached_block(11) is None
    assert pool.evicted_block_ids == [1]


def test_touch_takes_block_off_queue_and_shares_it():
    pool = BlockPool(4)
    (b,) = pool.get_new_blocks(1)
    pool.cache_full_blocks([b], [11])
    # 두 요청이 함께 쓰면 ref_cnt는 2다. 하나가 돌려줘도 줄에 서지 않는다.
    pool.touch([b])
    assert b.ref_cnt == 2
    pool.free_blocks([b])
    assert pool.free_block_queue.block_ids() == [2, 3]
    # 둘 다 돌려줘야(ref_cnt 0) 줄 뒤에 선다.
    pool.free_blocks([b])
    assert pool.free_block_queue.block_ids() == [2, 3, 1]
    # 다시 찾으면(touch) 줄에서 빠지고 ref_cnt가 1이 된다.
    pool.touch([pool.get_cached_block(11)])
    assert (b.ref_cnt, pool.free_block_queue.block_ids()) == (1, [2, 3])


def test_block_hash_chains_parent():
    a = block_hashes_for(list(range(10)), 4)
    # 꽉 찬 block만 hash를 갖는다. token 10개, block 4면 2개.
    assert len(a) == 2
    # block 1의 hash는 block 0의 hash를 부모로 쓴다.
    assert a[1] == hash_block_tokens(a[0], range(4, 8))
    # 앞 token이 다르면 block 1의 token이 같아도 hash가 다르다.
    b = block_hashes_for([99, 1, 2, 3, 4, 5, 6, 7], 4)
    assert a[1] != b[1]


def test_get_computed_blocks_stops_before_last_token():
    m = KVCacheManager(8, 4)
    a = _req("A", range(8))
    m.allocate_slots(a, 8)
    m.free(a)
    # 같은 8 token이면 두 block을 모두 찾을 수 있어도 마지막 token은 다시 계산해야 하므로 block 1개만 쓴다.
    # 실제: max_cache_hit_length = request.num_tokens - 1.
    hits, n = m.get_computed_blocks(_req("B", range(8)))
    assert ([b.block_id for b in hits], n) == ([1], 4)
    # 9 token이면 두 block 모두 hit이다.
    _, n = m.get_computed_blocks(_req("C", range(9)))
    assert n == 8
    # 첫 block이 다르면 뒤 block이 같아도 찾지 못한다(처음 없는 곳에서 멈춘다).
    _, n = m.get_computed_blocks(_req("D", [99, 1, 2, 3, 4, 5, 6, 7, 8]))
    assert n == 0


def test_caching_off_finds_nothing():
    m = KVCacheManager(8, 4, enable_caching=False)
    a = _req("A", range(9))
    m.allocate_slots(a, 9)
    m.free(a)
    # prefix caching을 끄면 hash를 붙이지 않으므로 같은 prompt도 찾지 못한다.
    assert m.get_computed_blocks(_req("B", range(9))) == ([], 0)
    assert m.block_pool.cached_block_ids() == []


def test_shortage_returns_none_and_changes_nothing():
    m = KVCacheManager(3, 4)
    m.allocate_slots(_req("A", range(8)), 8)
    before = m.block_pool.free_block_queue.block_ids()
    # null block을 빼면 2개뿐인데 A가 모두 가졌다. 1개를 더 원하면 None이고 줄은 그대로다.
    assert m.allocate_slots(_req("B", range(100, 104)), 4) is None
    assert m.block_pool.free_block_queue.block_ids() == before


def test_full_sequence_must_fit():
    m = KVCacheManager(4, 4)
    r = _req("C", range(13))
    # 이번 몫은 token 4개(block 1개)뿐이어도 전체 13개(block 4개)가 들어갈 자리가 없으면 받지 못한다.
    # 앞 단계의 글: waiting 요청은 전체 token이 다 들어갈 block이 있어야 받는다.
    assert m.allocate_slots(r, 4, full_sequence_must_fit=True) is None
    # 같은 요청도 이 검사 없이 이번 몫만 보면 받는다. null block 다음인 1번이다.
    assert m.allocate_slots(r, 4) == [1]


def test_free_hands_back_tail_block_first():
    m = KVCacheManager(8, 4)
    a = _req("A", range(10))
    assert m.allocate_slots(a, 10) == [1, 2, 3]
    m.free(a)
    # 글: 끝 block부터 넘기므로 첫 block(1)이 줄 맨 뒤에 서서 가장 늦게 나간다.
    assert m.block_pool.free_block_queue.block_ids() == [3, 4, 5, 6, 7, 2, 1]
    # 앞 block부터 넘기면 첫 block이 hash 있는 block 가운데 가장 먼저 나간다.
    m2 = KVCacheManager(8, 4)
    m2.free_tail_first = False
    a2 = _req("A", range(10))
    m2.allocate_slots(a2, 10)
    m2.free(a2)
    assert m2.block_pool.free_block_queue.block_ids() == [3, 4, 5, 6, 7, 1, 2]
