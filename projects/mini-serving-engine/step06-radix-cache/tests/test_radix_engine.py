"""radix tree manager를 engine에 끼워도 scheduler와 model runner가 그대로 도는지 본다.

글: "SGLang의 radix tree는 prefix를 어떻게 찾고 지울까? (radix_cache.py 읽기)"
"""

from mini_engine import EngineConfig, EngineCore, Request
from mini_engine.radix_kv_cache_manager import RadixKVCacheManager, extra_key_of
from mini_engine.radix_scenarios import make_radix_core, radix_manager, radix_prompts


def run_batch(prefix_cache: str) -> dict[str, list[int]]:
    """같은 system prompt를 쓰는 요청 셋을 한꺼번에 넣고 출력 token을 모은다."""
    core = EngineCore(
        EngineConfig(block_size=4, num_gpu_blocks=16, prefix_cache=prefix_cache)  # type: ignore[arg-type]
    )
    p = radix_prompts()
    core.add_request(Request("A", p["A"], max_tokens=3))
    core.run_until_done()
    for name in "BE":
        core.add_request(Request(name, p[name], max_tokens=3))
    core.run_until_done()
    return {r: ids for rec in core.history for r, ids in rec.new_token_ids.items() if ids} | {
        f"hit-{r}": [n] for rec in core.history for r, n in rec.prefix_hits.items()
    }


def test_same_tokens_as_block_hash_engine():
    hash_out, radix_out = run_batch("hash"), run_batch("radix")
    # hit한 KV를 다시 써도 출력 token은 처음부터 계산한 것과 같아야 한다. 두 방법 모두 B, E가 8 token을 hit한다.
    assert radix_out == hash_out
    assert (radix_out["hit-B"], radix_out["hit-E"]) == ([8], [8])


def test_extra_key_separates_branches():
    core = make_radix_core()
    p = radix_prompts()
    core.add_request(Request("A", p["A"], max_tokens=1, cache_salt="team-a"))
    core.run_until_done()
    core.add_request(Request("B", p["B"], max_tokens=1, cache_salt="team-b"))
    core.run_until_done()
    # 글: extra key가 다른 요청끼리는 가지를 나눠 쓰지 않는다. 같은 system prompt라도 hit 0.
    assert core.history[-1].prefix_hits["B"] == 0
    assert extra_key_of(Request("x", [1, 2], 1, cache_salt="team-b")) == "salt=team-b"
    # root 아래 가지가 둘이다.
    assert len(radix_manager(core).tree.root.children) == 2


def test_finished_request_pages_go_to_tree():
    m = RadixKVCacheManager(31, 1)
    a = Request("A", radix_prompts()["A"], max_tokens=1)
    m.allocate_slots(a, a.num_tokens)
    a.num_computed_tokens = a.num_tokens
    m.free(a)
    # 끝난 요청의 page는 빈 page 줄로 가지 않고 tree가 가진다. 그래도 지울 수 있으므로 쓸 수 있는 수에 든다.
    assert (len(m.allocator.free_pages), m.tree.total_size(), m.num_free_blocks) == (20, 10, 30)


def test_preempted_request_finds_its_own_kv():
    m = RadixKVCacheManager(6, 4)
    q = Request("Q", list(range(101, 109)), max_tokens=8)
    m.allocate_slots(q, q.num_tokens)
    q.num_computed_tokens = q.num_tokens
    # 선점: scheduler는 free를 부른 뒤 계산을 마친 token 수를 0으로 둔다. free가 계산한 8 token을 tree에 넣는다.
    m.free(q)
    q.num_computed_tokens = 0
    # 다시 들어올 때 상한 7을 page 4로 내려 맞춘 4 token을 찾는다. 남은 block을 hit하는 vLLM과 같은 효과다.
    assert m.get_computed_blocks(q)[1] == 4
