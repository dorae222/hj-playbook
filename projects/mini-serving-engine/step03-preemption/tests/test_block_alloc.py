"""KVCacheManager가 block을 나눠 주고 돌려받는 규칙을 본다.

글: "KV cache가 모자라면 scheduler는 누구를 내보낼까? (선점과 재계산)"
글의 예제는 block 하나에 token 4개다. 요청이 들고 있어야 할 block 수 = ceil(token 수 / 4).
"""

from mini_engine.kv_cache_manager import KVCacheManager, cdiv
from mini_engine.request import Request


def _req(name: str, num_tokens: int, computed: int = 0) -> Request:
    """prompt num_tokens개, 계산을 마친 수 computed인 요청."""
    r = Request(name, list(range(num_tokens)), max_tokens=8)
    r.num_computed_tokens = computed
    return r


def test_cdiv_is_blocks_needed():
    # 글: A와 B는 token 8개라 block 2개, C는 12개라 3개, D는 4개라 1개, 9개면 3개가 필요하다.
    assert [cdiv(n, 4) for n in (8, 12, 4, 9)] == [2, 3, 1, 3]


def test_allocate_takes_from_front():
    m = KVCacheManager(10, 4)
    # 빈 block 줄의 앞(0, 1)부터 꺼낸다. 글의 처음 block 지도 "AB........"가 이렇게 생긴다.
    assert m.allocate_slots(_req("A", 4), 4) == [0]
    assert m.allocate_slots(_req("B", 4), 4) == [1]
    assert m.num_free_blocks == 8


def test_no_new_block_until_full():
    m = KVCacheManager(10, 4)
    r = _req("A", 8)
    m.allocate_slots(r, 5)
    r.num_computed_tokens = 5
    # token 5개 → 6개는 같은 block 2개 안이라 새 block이 없다.
    assert m.allocate_slots(r, 1) == []
    r.num_computed_tokens = 8
    # 8개가 꽉 찬 뒤 하나 더(9개)면 새 block 하나. 글: step 5에 네 요청 모두 새 block이 하나씩 필요하다.
    assert len(m.allocate_slots(r, 1)) == 1


def test_shortage_returns_none_and_changes_nothing():
    m = KVCacheManager(2, 4)
    m.allocate_slots(_req("A", 8), 8)
    before = list(m.free_block_queue)
    # 빈 block이 0개인데 하나를 원하면 None이고, 빈 줄과 표는 그대로다.
    assert m.allocate_slots(_req("B", 1), 1) is None
    assert list(m.free_block_queue) == before
    assert "B" not in m.req_to_blocks


def test_full_sequence_must_fit():
    m = KVCacheManager(3, 4)
    r = _req("C", 13)
    # 이번 몫은 token 4개(block 1개)뿐이어도 전체 13개(block 4개)가 들어갈 자리가 없으면 받지 못한다.
    # 글: waiting 요청은 전체 token이 다 들어갈 block이 있어야 받는다(scheduler_reserve_full_isl, 기본 True).
    assert m.allocate_slots(r, 4, full_sequence_must_fit=True) is None
    # 같은 요청도 이 검사 없이 이번 몫만 보면 받는다.
    assert m.allocate_slots(r, 4) == [0]


def test_free_puts_tail_block_first():
    m = KVCacheManager(10, 4)
    m.free_block_queue.clear()
    m.req_to_blocks["A"] = [0, 2, 8]
    m.free(_req("A", 9))
    # 뒤 block부터 돌려주고 빈 줄의 앞에 넣는다. 다음에 block을 원하는 요청은 8을 먼저 받는다.
    assert list(m.free_block_queue) == [8, 2, 0]
    # 돌려준 요청은 block을 하나도 들고 있지 않다.
    assert m.get_block_ids("A") == []
