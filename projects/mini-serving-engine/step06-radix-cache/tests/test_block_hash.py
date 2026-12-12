"""block hash가 글의 표와 같은 값을 내는지 본다.

글: "prefix cache hit은 코드에서 어떻게 판정될까? (block hash)"
글의 말: block hash는 (부모 hash, 이 block의 token, extra key)를 sha256으로 hash한 32바이트다.
첫 block의 부모 자리에는 NONE_HASH를 넣고, PYTHONHASHSEED를 따로 정하지 않으면 NONE_HASH는
고정 문자열 "vllm-none-hash"의 SHA-256이다.
"""

import pytest

from mini_engine import kv_cache_utils
from mini_engine.kv_cache_utils import (
    block_hashes_for,
    get_request_block_hasher,
    hash_block_tokens,
    init_none_hash,
    short_hash,
)
from mini_engine.prefix_scenarios import builtin_hash_of_none, hash_example_prompts, hash_table
from mini_engine.request import Request
from mini_engine.scenarios import POOL_BLOCK_SIZE, SYSTEM_PROMPT_IDS


@pytest.fixture(autouse=True)
def _default_none_hash(monkeypatch):
    """테스트마다 PYTHONHASHSEED가 없는 상태의 NONE_HASH로 시작한다."""
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    init_none_hash()
    yield
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    init_none_hash()


def test_none_hash_is_sha256_of_fixed_string():
    # 글의 출력 "NONE_HASH 066b1e89": PYTHONHASHSEED가 없으면 "vllm-none-hash"의 SHA-256이다.
    assert short_hash(kv_cache_utils.NONE_HASH) == "066b1e89"
    # 글의 말: SHA-256 digest는 32바이트다.
    assert len(kv_cache_utils.NONE_HASH) == 32


def test_none_hash_follows_pythonhashseed(monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    # 글의 말: PYTHONHASHSEED를 정하면 NONE_HASH가 바뀌고, 그래서 모든 block hash가 바뀐다.
    assert short_hash(init_none_hash()) != "066b1e89"
    assert short_hash(hash_block_tokens(None, SYSTEM_PROMPT_IDS[:4])) != "baa3d12f"


def test_hash_table_matches_post():
    table = hash_table()
    # 글의 표 "요청마다 block hash": A는 꽉 찬 block 2개.
    assert table["A"] == ["baa3d12f", "c7f36bf7"]
    # 같은 표: B는 앞 둘이 A와 같고 셋째 block이 더 있다.
    assert table["B"] == ["baa3d12f", "c7f36bf7", "fc88f59d"]
    # 같은 표: D의 둘째 block은 token이 A의 둘째와 같지만 앞 block이 달라 hash가 다르다.
    assert table["D"] == ["5a197c33", "f0744c44"]


def test_tokens_only_hash_collides():
    table = hash_table(hash_algo="tokens_only")
    # 글의 비교 "부모 hash를 빼면": A의 둘째와 D의 둘째가 fba6b4b1로 같아진다.
    assert table["A"][1] == table["D"][1] == "fba6b4b1"
    # 같은 비교: 첫 block은 token이 달라 여전히 다르다(c68e1b83, 24000b88).
    assert (table["A"][0], table["D"][0]) == ("c68e1b83", "24000b88")


def test_only_full_blocks_are_hashed():
    prompts = hash_example_prompts()
    # 글의 말 "꽉 찬 block에만 hash가 붙는다": A 10 token → hash 2개, 남는 2 token은 hash하지 않는다.
    assert len(block_hashes_for(prompts["A"], POOL_BLOCK_SIZE)) == 2
    # B 14 token → 3개. 남는 2 token은 hash하지 않는다.
    assert len(block_hashes_for(prompts["B"], POOL_BLOCK_SIZE)) == 3


def test_cache_salt_changes_every_hash():
    b = hash_example_prompts()["B"]
    salted = block_hashes_for(b, POOL_BLOCK_SIZE, first_extra_keys=(("cache_salt", "team-b"),))
    # 글의 출력: cache_salt 'team-b'를 붙인 B의 첫 hash는 6b955563.
    assert short_hash(salted[0]) == "6b955563"
    # 글의 말: salt는 첫 block에만 넣지만 사슬이라 뒤 hash도 모두 바뀐다.
    assert all(s != h for s, h in zip(salted, block_hashes_for(b, POOL_BLOCK_SIZE), strict=True))


def test_request_hasher_puts_salt_in_first_block_only():
    hasher = get_request_block_hasher(POOL_BLOCK_SIZE)
    req = Request("B", hash_example_prompts()["B"], 1, cache_salt="team-b")
    req.set_block_hasher(hasher)
    # 요청이 들고 다니는 hash도 글의 값과 같다(요청 경로와 목록 경로가 같은 hash를 낸다).
    assert [short_hash(h) for h in req.block_hashes] == ["6b955563", "a2c3674c", "bba7ee4c"]


def test_lora_key_has_name_and_path():
    hasher = get_request_block_hasher(POOL_BLOCK_SIZE)
    a = hash_example_prompts()["A"]
    plain = Request("A", a, 1)
    same_name = Request("A1", a, 1, lora=("sql", "/adapters/v1"))
    other_path = Request("A2", a, 1, lora=("sql", "/adapters/v2"))
    for r in (plain, same_name, other_path):
        r.set_block_hasher(hasher)
    # 글(고친 문장)의 말: LoRA extra key는 ("lora", 이름, 경로)다. LoRA가 붙으면 hash가 바뀐다.
    assert plain.block_hashes[0] != same_name.block_hashes[0]
    # 같은 이름이라도 경로가 다르면 다른 adapter라 hash가 다르다.
    assert same_name.block_hashes[0] != other_path.block_hashes[0]
    # LoRA는 모든 block에 들어간다. 둘째 block도 다르다.
    assert same_name.block_hashes[1] != other_path.block_hashes[1]


def test_decode_adds_hash_when_block_fills():
    req = Request("A", hash_example_prompts()["A"], 4)
    req.set_block_hasher(get_request_block_hasher(POOL_BLOCK_SIZE))
    # prompt 10 token → hash 2개.
    assert len(req.block_hashes) == 2
    req.append_output_token_ids([1])
    # 11 token: 셋째 block이 아직 차지 않았다.
    assert len(req.block_hashes) == 2
    req.append_output_token_ids([2])
    # 글의 말: 출력 token이 붙어 block이 꽉 차면 그때 hash를 더한다. 12 token → 3개.
    assert len(req.block_hashes) == 3
    # 더한 hash는 처음부터 다시 만든 것과 같다. 앞 hash를 다시 만들지 않고 이어 붙인다.
    assert req.block_hashes == block_hashes_for(req.all_token_ids, POOL_BLOCK_SIZE)


def test_builtin_hash_of_none_is_constant():
    result = builtin_hash_of_none()
    # 글의 말: Python 3.12부터 hash(None)은 PYTHONHASHSEED와 상관없는 상수다.
    assert result["1"][0] == result["2"][0]
    # 문자열의 hash는 seed에 따라 바뀐다. 내장 hash()로 block hash를 만들던 때의 문제다.
    assert result["1"][1] != result["2"][1]
