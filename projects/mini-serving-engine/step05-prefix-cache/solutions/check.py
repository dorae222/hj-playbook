"""step05 과제의 답을 코드로 확인한다. 이 단계 폴더에서 `uv run python -m solutions.check`."""

from __future__ import annotations

from mini_engine.prefix_scenarios import (
    hash_example_prompts,
    make_hash_core,
    probe,
    shared_prefix_hit,
)
from mini_engine.request import Request
from mini_engine.scenarios import SYSTEM_PROMPT_IDS

# 과제 1에서 둘째 block에 넣는 "다른 4 token". 예제의 다른 번호와 겹치지 않는다.
OTHER_IDS = [8001, 8002, 8003, 8004]
# 과제 2에서 훑을 block 크기, 공통 prefix 길이, 질문 길이.
BLOCK_SIZES = (4, 16, 64)
PREFIX_LENS = range(1, 140)
QUESTION_LENS = range(0, 25)


def hit_after_a(token_ids: list[int], salt: str | None = None, a_salt: str | None = None) -> int:
    """A(a_salt를 붙여)가 끝난 뒤 token_ids(salt를 붙여)가 찾는 token 수."""
    core = make_hash_core()
    core.add_request(Request("A", hash_example_prompts()["A"], 1, cache_salt=a_salt))
    core.step()
    return probe(core, Request("X", token_ids, 1, cache_salt=salt)).hit_tokens


def check_chain() -> None:
    """과제 1: 요청 다섯의 hit."""
    s = SYSTEM_PROMPT_IDS
    cases = {
        "(a) S1~S8 + 1": (s + [2001], 8),
        "(b) S5~S8 + S1~S4 + 2": (s[4:] + s[:4] + [2001, 2002], 0),
        "(c) S1~S8": (s, 4),
        "(d) A와 같은 prompt": (hash_example_prompts()["A"], 8),
        "(e) S1~S4 + 다른 4 + S5~S8": (s[:4] + OTHER_IDS + s[4:], 4),
    }
    for label, (ids, expected) in cases.items():
        hit = hit_after_a(ids)
        print(f"과제 1: {label} → hit {hit}")
        assert hit == expected


def expected_hit(prefix: int, question: int, block: int) -> int:
    """과제 2의 식: 공통 prefix와 상한(token 수 - 1) 가운데 짧은 쪽을 block 배수로 내린다."""
    return min(prefix, prefix + question - 1) // block * block


def check_formula() -> None:
    """과제 2: 식과 실제 KVCacheManager의 hit이 모든 조합에서 같은지."""
    count = 0
    for block in BLOCK_SIZES:
        for prefix in PREFIX_LENS:
            for question in QUESTION_LENS:
                assert shared_prefix_hit(prefix, question, block) == expected_hit(
                    prefix, question, block
                )
                count += 1
    print(f"과제 2: {count}개 조합에서 식이 맞다")
    print(f"과제 2: prefix 341 질문 20 block 64 → {expected_hit(341, 20, 64)}")
    print(f"과제 2: 같은 1024 token을 다시 보내면 block 64 → {expected_hit(1024, 0, 64)}")
    assert (expected_hit(341, 20, 64), expected_hit(1024, 0, 64)) == (320, 960)


def check_salt() -> None:
    """과제 3: A와 B의 salt 조합마다 B의 hit."""
    b = hash_example_prompts()["B"]
    cases = [
        (None, "team-b", 0),
        ("team-b", "team-b", 8),
        ("team-a", "team-b", 0),
        ("team-b", None, 0),
    ]
    for a_salt, b_salt, expected in cases:
        hit = hit_after_a(b, b_salt, a_salt)
        print(f"과제 3: A salt {a_salt}, B salt {b_salt} → B hit {hit}")
        assert hit == expected


def main() -> None:
    """세 과제의 답을 차례로 확인한다."""
    check_chain()
    check_formula()
    check_salt()
    print("모두 맞다")


if __name__ == "__main__":
    main()
