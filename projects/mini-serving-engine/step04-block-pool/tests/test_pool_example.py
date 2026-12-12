"""글의 block pool 예제(block 8개에 요청 A, C, B)가 글의 표와 같은지 본다.

글: "vLLM은 KV cache block을 어떻게 나눠 주고 돌려받을까? (kv_cache_manager와 block_pool)"
예제: block 8개(0번은 null block), block 하나에 token 4개. A = system 8 + 질문 2 = 10 token,
B = 같은 system 8 + 질문 6 = 14 token, C = 겹치는 것 없는 22 token. A, C, B 순서로 하나씩 들어와
출력 token 하나를 내고 끝난다.
"""

import pytest

from mini_engine.config import ModelConfig
from mini_engine.scenarios import (
    b_hit_tokens,
    block_bytes_table,
    pool_event,
    pool_example_prompts,
    run_pool_example,
)

GIB = 1024**3


def test_prompt_lengths():
    # 글: A 10, B 14, C 22 token. A와 B는 앞 8 token이 같다.
    p = pool_example_prompts()
    assert {k: len(v) for k, v in p.items()} == {"A": 10, "B": 14, "C": 22}
    assert p["A"][:8] == p["B"][:8]
    assert not set(p["C"]) & set(p["A"])


def test_queue_table():
    events = run_pool_example()
    rows = [(e.when, e.taken, e.evicted, e.queue) for e in events[:6]]
    # 글의 표 여섯 줄 그대로다.
    assert rows == [
        ("처음", [], [], [1, 2, 3, 4, 5, 6, 7]),
        # A는 block 3개를 앞에서 꺼낸다. 꽉 찬 1, 2에만 hash가 붙는다.
        ("A 도착", [1, 2, 3], [], [4, 5, 6, 7]),
        # 끝 block부터 3, 2, 1. hash 없는 3은 앞에, 2와 1은 뒤에.
        ("A 끝", [], [], [3, 4, 5, 6, 7, 2, 1]),
        # C는 6개가 필요하다. 3~7을 꺼내고 여섯째로 2를 꺼내며 2의 hash를 지운다.
        ("C 도착", [3, 4, 5, 6, 7, 2], [2], [1]),
        # C의 끝 block 2(덜 참)는 앞에, 7, 6, 5, 4, 3은 뒤에.
        ("C 끝", [], [], [2, 1, 7, 6, 5, 4, 3]),
        # B는 block 1(token 4개)을 찾고, 새 block 3개를 꺼내며 7, 6의 hash를 지운다.
        ("B 도착", [2, 7, 6], [7, 6], [5, 4, 3]),
    ]


def test_b_finds_four_tokens_and_computes_ten():
    b = pool_event(run_pool_example(), "B 도착")
    # 글: B는 token 4개를 cache에서 찾고 나머지 10개를 계산한다. block table은 [1, 2, 7, 6].
    assert b.hit_tokens == 4
    assert 14 - b.hit_tokens == 10
    assert b.block_table == [1, 2, 7, 6]


def test_without_c_b_finds_eight():
    b = pool_event(run_pool_example(("A", "B")), "B 도착")
    # 글: C가 없으면 B는 system prompt 8 token을 모두 찾고 6개만 계산한다.
    assert (b.hit_tokens, b.block_table[:2]) == (8, [1, 2])


def test_head_first_free_loses_everything():
    events = run_pool_example(free_tail_first=False)
    # 글: 앞 block부터 돌려주면 A 끝의 줄은 [3, 4, 5, 6, 7, 1, 2]이고, C가 첫 block 1을 가져간다.
    assert pool_event(events, "A 끝").queue == [3, 4, 5, 6, 7, 1, 2]
    assert pool_event(events, "C 도착").evicted == [1]
    assert pool_event(events, "C 끝").queue == [1, 2, 3, 4, 5, 6, 7]
    # B는 첫 block이 없으므로 둘째 block이 남아 있어도 하나도 찾지 못하고 14개를 모두 계산한다.
    b = pool_event(events, "B 도착")
    assert (b.hit_tokens, b.evicted) == (0, [2, 3, 4])


@pytest.mark.parametrize(
    ("num_blocks", "hit", "evicted_at_b"),
    [
        # 글의 예제를 block 수만 바꿔 돌린 값(글이 함께 낸 시뮬레이션). 7개면 하나도 못 찾고 2, 6, 5를 내보낸다.
        (7, 0, [2, 6, 5]),
        # 8개(기본)면 4 token.
        (8, 4, [7, 6]),
        # 9개면 8 token. B가 꺼내며 7을 내보낸다.
        (9, 8, [7]),
        # 10개면 8 token이고 아무것도 내보내지 않는다.
        (10, 8, []),
    ],
)
def test_block_count_changes_hit(num_blocks, hit, evicted_at_b):
    b = pool_event(run_pool_example(num_gpu_blocks=num_blocks), "B 도착")
    assert (b.hit_tokens, b.evicted) == (hit, evicted_at_b)


@pytest.mark.parametrize(
    ("c_len", "c_evicted", "hit"),
    [
        # 글의 예제를 C 길이만 바꿔 돌린 값. 20 token 이하(block 5개 이하)면 A의 block을 건드리지 않아 B는 8 token을 찾는다.
        (16, [], 8),
        (18, [], 8),
        (20, [], 8),
        # 21~24 token(block 6개)이면 A의 둘째 block 2를 가져가 B는 4 token.
        (21, [2], 4),
        (22, [2], 4),
        (24, [2], 4),
        # 26 token 이상(block 7개)이면 1과 2를 모두 가져가 B는 0.
        (26, [2, 1], 0),
        (28, [2, 1], 0),
    ],
)
def test_c_length_changes_hit(c_len, c_evicted, hit):
    events = run_pool_example(c_len=c_len)
    assert pool_event(events, "C 도착").evicted == c_evicted
    assert b_hit_tokens(c_len=c_len) == hit


def test_qwen_block_bytes():
    # 글: Qwen3-0.6B는 token 하나에 114,688 byte(112 KiB).
    assert ModelConfig().kv_bytes_per_token == 114_688
    # 글: block 4 → 458,752 B = 0.44 MiB(layer 하나 16 KiB), 16 → 1,835,008 B(64 KiB), 64 → 7,340,032 B(256 KiB).
    assert block_bytes_table() == [
        (4, 458_752, 16 * 1024),
        (16, 1_835_008, 64 * 1024),
        (64, 7_340_032, 256 * 1024),
    ]
    # 글: block 64 하나의 KV는 7 MiB.
    assert 7_340_032 / 1024**2 == 7.0


def test_ten_gib_blocks_and_tokens():
    m = ModelConfig()
    # 글: KV cache 10 GiB에 block 16이면 5,851개(token 93,616개), 최대 길이 요청 2.29개.
    n16 = m.num_blocks_in(10 * GIB, 16)
    assert (n16, n16 * 16) == (5_851, 93_616)
    assert round(n16 * 16 / m.max_position_embeddings, 2) == 2.29
    # 글: block 64면 1,462개(token 93,568개), 2.28개. block이 커지면 남는 byte가 커져 조금 줄어든다.
    n64 = m.num_blocks_in(10 * GIB, 64)
    assert (n64, n64 * 64) == (1_462, 93_568)
    assert round(n64 * 64 / m.max_position_embeddings, 2) == 2.28
