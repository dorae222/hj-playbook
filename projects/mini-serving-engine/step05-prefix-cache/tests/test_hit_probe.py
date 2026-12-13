"""hit 찾기가 글의 출력과 같은지 본다: 앞 hash부터 찾다가 처음 없는 곳에서 멈춘다.

글: "prefix cache hit은 코드에서 어떻게 판정될까? (block hash)"
글의 말: 찾는 길이의 상한은 token 수 - 1이다. 마지막 token은 logits를 얻으려고 늘 다시 계산한다.
모든 layer가 같은 attention을 쓰는 모델에서 hit은 언제나 block 크기의 배수다.
"""

import pytest

from mini_engine.kv_cache_utils import short_hash
from mini_engine.prefix_scenarios import (
    block_size_sweep,
    probe_b,
    prompt_length_sweep,
    real_scale_table,
    shared_prefix_hit,
    wrong_reuse_demo,
)


def test_b_after_a_and_c():
    r = probe_b(after_c=True)
    # 글의 출력 "B token 14개, 찾는 길이의 상한 13, 찾아볼 hash 3개".
    assert (r.num_tokens, r.max_length, r.num_probes) == (14, 13, 3)
    # 같은 출력: hash 1은 block 1에 있고, hash 2는 C가 block 2를 가져가 없어 멈춘다. hash 3은 보지 않는다.
    assert [(short_hash(p.block_hash), p.block_id) for p in r.probes] == [
        ("baa3d12f", 1),
        ("c7f36bf7", None),
    ]
    # 같은 출력: hit 4 token, 새로 계산할 token 10.
    assert (r.hit_tokens, r.new_tokens) == (4, 10)


def test_b_after_a_only():
    r = probe_b(after_c=False)
    # 글의 말: C가 없으면 hash 둘을 찾고 셋째(fc88f59d)에서 멈춘다.
    assert [p.block_id is not None for p in r.probes] == [True, True, False]
    assert short_hash(r.probes[-1].block_hash) == "fc88f59d"
    # hit 8 token, 새로 계산할 token 6.
    assert (r.hit_tokens, r.new_tokens) == (8, 6)


def test_salt_stops_at_first_hash():
    r = probe_b(after_c=False, cache_salt="team-b")
    # 글의 출력: salt를 붙인 B는 첫 hash(6b955563)부터 없어 hit 0.
    assert short_hash(r.probes[0].block_hash) == "6b955563"
    assert (len(r.probes), r.hit_tokens) == (1, 0)


def test_prompt_length_sweep():
    # 글의 표 "B의 길이를 바꾸면"(A만 끝난 뒤): (길이, 상한, hit, 새로 계산할 token).
    assert prompt_length_sweep() == [
        # 8 token이면 상한이 7이라 hash 하나만 찾는다. 앞 8 token이 같아도 hit은 4다.
        (8, 7, 4, 4),
        # 9 token부터 hash 둘을 찾아 hit 8.
        (9, 8, 8, 1),
        (10, 9, 8, 2),
        (11, 10, 8, 3),
        (12, 11, 8, 4),
        # 13 token부터 hash 셋을 찾아보지만 셋째는 A에 없어 hit은 그대로 8이다.
        (13, 12, 8, 5),
        (14, 13, 8, 6),
    ]


def test_block_size_sweep():
    # 글의 표 "block 크기를 바꾸면": (block 크기, 요청, 찾아볼 hash 수, hit).
    assert block_size_sweep() == [
        # block 2: B는 hash 6개를 찾아볼 수 있고 hit 8. S만 보낸 8 token은 상한 7이라 hash 3개, hit 6.
        (2, "B 14 token", 6, 8),
        (2, "S만 8 token", 3, 6),
        # block 4: 글의 기본 예제. S만 보내면 hit 4.
        (4, "B 14 token", 3, 8),
        (4, "S만 8 token", 1, 4),
        # block 8: S만 보내면 상한 7이 block 하나에도 못 미쳐 hit 0.
        (8, "B 14 token", 1, 8),
        (8, "S만 8 token", 0, 0),
    ]


def test_hit_is_block_multiple():
    # 글의 말: 모든 layer가 같은 attention을 쓰는 모델에서 hit은 언제나 block 크기의 배수다.
    for size, _, _, hit in block_size_sweep():
        assert hit % size == 0


@pytest.mark.parametrize(
    ("prefix", "block", "hit", "recompute", "mib"),
    [
        # 글의 표(Qwen3-0.6B, 질문 20 token): prefix 80, block 16 → 80을 모두 찾는다(5 block, 8.75 MiB).
        (80, 16, 80, 0, 8.75),
        # prefix 80, block 64 → 64만 찾고 16을 다시 계산한다(7 MiB).
        (80, 64, 64, 16, 7.0),
        # prefix 341, block 16 → 336(21 block), 5를 다시 계산한다(36.75 MiB).
        (341, 16, 336, 5, 36.75),
        # prefix 341, block 64 → 320(5 block), 21을 다시 계산한다(35 MiB).
        (341, 64, 320, 21, 35.0),
    ],
)
def test_real_scale(prefix, block, hit, recompute, mib):
    rows = {(p, b): (h, r, m) for p, b, h, r, m in real_scale_table()}
    assert rows[(prefix, block)] == (hit, recompute, mib)


@pytest.mark.parametrize(
    ("prompt", "block", "hit"),
    [
        # 글의 표 "같은 prompt를 다시 보내면": 1024 token, block 16 → 1008(마지막 block 16 token을 다시 계산).
        (1024, 16, 1008),
        # 1024 token, block 64 → 960. 마지막 token 하나 때문에 block 하나(64 token)를 통째로 다시 계산한다.
        (1024, 64, 960),
        # 1025 token이면 상한이 1024라 block 16, 64 모두 1024를 찾고 1 token만 계산한다.
        (1025, 16, 1024),
        (1025, 64, 1024),
    ],
)
def test_same_prompt_resent(prompt, block, hit):
    assert shared_prefix_hit(prompt, 0, block) == hit


def test_wrong_reuse_without_parent_hash():
    result = wrong_reuse_demo()
    sha, tok = result["sha256"], result["tokens_only"]
    # 글의 말: 부모 hash를 넣으면 앞 block이 다른 D의 둘째 block을 찾지 않는다. E는 P의 첫 block만 찾는다.
    assert sha.hit_tokens == 4
    # 찾은 KV는 hit 없이 계산한 것과 같고, 출력 token도 같다.
    # 같다는 것은 float32 반올림 안에서다. hit 쪽은 앞 4 token을 따로 계산해 붙이므로 행렬 곱의 모양이
    # 달라지고, CPU와 BLAS에 따라 마지막 자리가 1e-6쯤 다를 수 있다(macOS 0.0, Linux CI 1.4e-6).
    # 틀린 재사용의 차이(> 0.1, 아래)와는 다섯 자리 넘게 떨어져 있다.
    assert sha.layer1_max_diff < 1e-5
    assert sha.token == sha.fresh_token
    # 글의 말: token만 hash하면 표가 두 block을 가려내지 못해 D의 둘째 block을 찾는다(hit 8).
    assert tok.hit_tokens == 8
    # layer 0의 Key는 token과 위치로만 정해져 같다. 그래서 첫 layer만 보면 틀린 것이 드러나지 않는다.
    assert tok.layer0_max_diff == 0.0
    # layer 1의 Key는 앞 문맥(X1~X4)을 담아 다르다. 이 KV를 다시 쓰면 답이 틀린다.
    assert tok.layer1_max_diff > 0.1
    assert tok.token != tok.fresh_token
