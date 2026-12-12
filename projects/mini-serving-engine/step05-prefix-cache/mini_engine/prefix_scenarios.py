"""block hash 글의 예제를 이 패키지로 돌리는 함수들. 테스트, 노트북, `python -m mini_engine`이 함께 쓴다.

예제는 앞 단계(step04)의 block pool 예제를 그대로 받는다. block 크기 4 token, A = S1~S8 + 질문 2 token,
B = S1~S8 + 6 token, C는 겹치지 않는 22 token이다. 여기에 요청 D = X1~X4 + S5~S8 + 2 token을 더한다.
D의 둘째 block은 token이 A의 2번과 같지만 앞 block이 다르다.

짝이 되는 실제 코드: hit 찾기는 KVCacheManager.get_computed_blocks가 FullAttentionManager.find_longest_cache_hit을
부르는 길이다.
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/single_type_kv_cache_manager.py#L899

실제 vLLM에서 hash마다 찾았는지를 보려면 그 함수에 로그를 넣어야 한다. 여기서는 HitProbe로 그 기록을 돌려받는다.
실제 vLLM의 hit은 요청이 schedule될 때 한 번 센다. 여기서는 요청을 넣지 않고 지금 cache 표에서 몇 token을
찾을지만 보는 probe도 둔다.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass

import numpy as np

from mini_engine.config import EngineConfig, ModelConfig
from mini_engine.engine_core import EngineCore
from mini_engine.fake_model import FAKE_HEAD_DIM
from mini_engine.kv_cache_manager import HitProbe, KVCacheManager
from mini_engine.kv_cache_utils import HashAlgo, block_hashes_for, short_hash
from mini_engine.request import Request
from mini_engine.scenarios import (
    POOL_BLOCK_SIZE,
    POOL_BUDGET,
    POOL_NUM_BLOCKS,
    SYSTEM_PROMPT_IDS,
    pool_example_prompts,
)

# D의 첫 block X1~X4와 질문 2 token. 글이 예로 든 번호다.
D_HEAD_IDS = [4001, 4002, 4003, 4004]
D_QUESTION_IDS = [5001, 5002]
# 글이 B에 붙여 본 cache_salt 값.
EXAMPLE_CACHE_SALT = "team-b"
# 잘못 다시 쓰는 예에서 쓰는 요청 P = S1~S4 + Y1~Y4 + 2 token. 첫 block이 A와 같고 둘째가 다르다.
P_TAIL_IDS = [7001, 7002, 7003, 7004, 7005, 7006]
# 잘못 다시 쓰는 예의 block 수. 요청 셋이 각각 block 3개를 써도 아무것도 내보내지 않을 만큼 넉넉하다.
WRONG_REUSE_NUM_BLOCKS = 16


def hash_example_prompts() -> dict[str, list[int]]:
    """글의 요청 A(10), B(14), D(10)의 token id."""
    prompts = pool_example_prompts()
    d = D_HEAD_IDS + SYSTEM_PROMPT_IDS[4:8] + D_QUESTION_IDS
    return {"A": prompts["A"], "B": prompts["B"], "D": d}


def hash_table(
    block_size: int = POOL_BLOCK_SIZE, hash_algo: HashAlgo = "sha256"
) -> dict[str, list[str]]:
    """요청마다 꽉 찬 block의 hash(앞 4바이트 16진수). 글의 표 "요청마다 block hash"와 같다.

    예:
        >>> hash_table()["B"]
        ['baa3d12f', 'c7f36bf7', 'fc88f59d']
    """
    return {
        name: [short_hash(h) for h in block_hashes_for(ids, block_size, hash_algo)]
        for name, ids in hash_example_prompts().items()
    }


@dataclass
class ProbeResult:
    """요청 하나의 hit 찾기 결과. 글의 출력 "B token 14개, 찾는 길이의 상한 13, 찾아볼 hash 3개"와 같다.

    Attributes:
        num_tokens: 요청의 token 수.
        max_length: 찾는 길이의 상한(token 수 - 1).
        num_probes: 찾아볼 수 있는 hash 수(상한 // block 크기).
        probes: 실제로 찾아본 hash와 그 결과. 처음 없는 곳에서 멈춰 num_probes보다 짧을 수 있다.
        hit_tokens: 찾은 token 수. block 크기의 배수.
    """

    num_tokens: int
    max_length: int
    num_probes: int
    probes: list[HitProbe]
    hit_tokens: int

    @property
    def new_tokens(self) -> int:
        """새로 계산할 token 수."""
        return self.num_tokens - self.hit_tokens

    def lines(self) -> list[str]:
        """글의 출력처럼 hash마다 한 줄. 예: "hash 1 baa3d12f -> block 1"."""
        return [
            f"hash {i} {short_hash(p.block_hash)} -> "
            + (f"block {p.block_id}" if p.block_id is not None else "없음, 멈춤")
            for i, p in enumerate(self.probes, start=1)
        ]


def make_hash_core(
    num_gpu_blocks: int = POOL_NUM_BLOCKS,
    block_size: int = POOL_BLOCK_SIZE,
    hash_algo: HashAlgo = "sha256",
    run_model: bool = False,
) -> EngineCore:
    """hash 예제용 engine core. 기본은 글의 block 8개, block 크기 4다."""
    cfg = EngineConfig(
        max_num_batched_tokens=POOL_BUDGET,
        num_gpu_blocks=num_gpu_blocks,
        block_size=block_size,
        prefix_caching_hash_algo=hash_algo,
        run_model=run_model,
    )
    return EngineCore(cfg)


def run_requests(core: EngineCore, prompts: list[tuple[str, list[int]]]) -> None:
    """요청을 하나씩 넣어 끝날 때까지 돌린다. 요청마다 출력 token 1개라 step 하나에 끝난다."""
    for name, ids in prompts:
        core.add_request(Request(name, ids, 1))
        core.step()


def probe(core: EngineCore, request: Request) -> ProbeResult:
    """요청을 넣지 않고, 지금 cache 표에서 그 요청이 몇 token을 찾을지만 본다."""
    manager: KVCacheManager = core.scheduler.kv_cache_manager
    hits, probes = manager.probe_cache_hit(request)
    max_length = request.get_max_cache_hit_length()
    return ProbeResult(
        num_tokens=request.num_tokens,
        max_length=max_length,
        num_probes=max_length // manager.block_size,
        probes=probes,
        hit_tokens=len(hits) * manager.block_size,
    )


def probe_b(after_c: bool = True, cache_salt: str | None = None) -> ProbeResult:
    """A가 끝난 뒤(after_c면 C도 끝난 뒤) B가 찾는 것. 글의 "B의 hit 찾기"와 같다.

    예: after_c=True면 hash 1이 block 1, hash 2에서 멈춰 hit 4. False면 hash 3에서 멈춰 hit 8.
    """
    prompts = pool_example_prompts()
    core = make_hash_core()
    order = ["A", "C"] if after_c else ["A"]
    run_requests(core, [(name, prompts[name]) for name in order])
    return probe(core, Request("B", prompts["B"], 1, cache_salt=cache_salt))


def prompt_length_sweep(lengths: range = range(8, 15)) -> list[tuple[int, int, int, int]]:
    """A만 끝난 뒤, B의 앞 n token만 보냈을 때 (n, 상한, hit token, 새로 계산할 token).

    예: 8 token이면 상한 7이라 hash 하나만 찾아 hit 4, 9 token이면 hit 8.
    """
    prompts = pool_example_prompts()
    core = make_hash_core()
    run_requests(core, [("A", prompts["A"])])
    rows = []
    for n in lengths:
        r = probe(core, Request(f"B{n}", prompts["B"][:n], 1))
        rows.append((n, r.max_length, r.hit_tokens, r.new_tokens))
    return rows


def block_size_sweep(sizes: tuple[int, ...] = (2, 4, 8)) -> list[tuple[int, str, int, int]]:
    """block 크기마다 A를 먼저 cache한 뒤 B(14)와 S만(8)이 찾는 것: (block 크기, 요청, 찾아볼 hash 수, hit)."""
    prompts = pool_example_prompts()
    rows = []
    for size in sizes:
        # 요청 하나가 block을 아무리 많이 써도 내보내지 않을 만큼 넉넉한 block 수.
        core = make_hash_core(num_gpu_blocks=32, block_size=size)
        run_requests(core, [("A", prompts["A"])])
        for name, ids in (("B 14 token", prompts["B"]), ("S만 8 token", SYSTEM_PROMPT_IDS)):
            r = probe(core, Request(name, ids, 1))
            rows.append((size, name, r.num_probes, r.hit_tokens))
    return rows


def shared_prefix_hit(prefix_len: int, question_len: int, block_size: int) -> int:
    """같은 prefix 뒤에 서로 다른 질문이 붙은 두 요청에서 둘째가 찾는 token 수.

    첫 요청을 계산해 cache에 남긴 뒤 둘째 요청의 hit을 실제 KVCacheManager로 센다.
    question_len이 0이면 같은 prompt를 그대로 다시 보낸 경우다.

    예: prefix 341, 질문 20, block 64 → 320(5 block). block 16이면 336.
    """
    prefix = list(range(10_000, 10_000 + prefix_len))
    first = Request("first", prefix + list(range(20_000, 20_000 + question_len)), 1)
    second = Request("second", prefix + list(range(30_000, 30_000 + question_len)), 1)
    if question_len == 0:
        second = Request("second", list(prefix), 1)
    # 두 요청이 모두 들어가고도 남을 block 수(null block 포함).
    manager = KVCacheManager(2 * (first.num_tokens // block_size + 2), block_size)
    manager.allocate_slots(first, first.num_tokens)
    manager.free(first)
    _, hit = manager.get_computed_blocks(second)
    return hit


def real_scale_table(
    prefixes: tuple[int, ...] = (80, 341),
    block_sizes: tuple[int, ...] = (16, 64),
    question_len: int = 20,
    model: ModelConfig | None = None,
) -> list[tuple[int, int, int, int, float]]:
    """(공통 prefix, block 크기, hit token, prefix 가운데 다시 계산할 token, hit한 KV MiB).

    prefix 길이는 PagedAttention 논문 Figure 16의 번역 실험 값(80, 341 token)이다.
    """
    model = model or ModelConfig()
    rows = []
    for prefix in prefixes:
        for size in block_sizes:
            hit = shared_prefix_hit(prefix, question_len, size)
            rows.append((prefix, size, hit, prefix - hit, model.kv_bytes(hit) / 2**20))
    return rows


@dataclass
class WrongReuse:
    """부모 hash를 빼면 무엇이 틀리는지 본 결과.

    Attributes:
        hit_tokens: E가 찾은 token 수.
        layer0_max_diff: E의 위치 0~7 layer 0 Key가 hit 없이 계산한 값과 가장 크게 다른 정도.
        layer1_max_diff: 같은 위치의 layer 1 Key 차이.
        token: E가 낸 출력 token.
        fresh_token: hit 없이 계산했을 때의 출력 token.
    """

    hit_tokens: int
    layer0_max_diff: float
    layer1_max_diff: float
    token: int
    fresh_token: int


def run_request_e(hash_algo: HashAlgo, enable_caching: bool) -> tuple[int, np.ndarray, int]:
    """P와 D를 돌린 뒤 E(= A와 같은 prompt)를 돌려 (hit token, E의 Key, E의 첫 출력 token)을 낸다.

    Args:
        hash_algo: block hash 방식.
        enable_caching: False면 hit 없이 E를 처음부터 계산한다. 비교할 기준값이다.

    Returns:
        (hit token 수, Key (10, 32): 앞 16열 layer 0, 뒤 16열 layer 1, 첫 출력 token id).
    """
    prompts = hash_example_prompts()
    p = SYSTEM_PROMPT_IDS[:4] + P_TAIL_IDS
    cfg = EngineConfig(
        max_num_batched_tokens=POOL_BUDGET,
        num_gpu_blocks=WRONG_REUSE_NUM_BLOCKS,
        block_size=POOL_BLOCK_SIZE,
        enable_prefix_caching=enable_caching,
        prefix_caching_hash_algo=hash_algo,
    )
    core = EngineCore(cfg)
    run_requests(core, [("P", p), ("D", prompts["D"])])
    # E가 끝나기 전에 KV를 읽어야 하므로 출력 token을 2개로 두고 첫 step 뒤에 읽는다.
    core.add_request(Request("E", prompts["A"], 2))
    core.step()
    k, _ = core.model_runner.read_kv("E")  # (10, 32)
    record = core.history[-1]
    return record.prefix_hits.get("E", 0), k, record.new_token_ids["E"][0]


def wrong_reuse_demo() -> dict[HashAlgo, WrongReuse]:
    """hash 방식마다 E가 찾는 token과, 찾은 KV가 hit 없이 계산한 KV와 얼마나 다른지.

    cache에는 P(S1~S4 + 다른 4 token + 2)와 D(X1~X4 + S5~S8 + 2)가 남아 있다. E는 A와 같은 S1~S8 + 2다.
    - sha256: E의 첫 hash는 P의 1번을 찾고 둘째 hash는 없다. hit 4, KV는 계산한 값과 같다.
    - tokens_only: 둘째 block hash가 token만으로 정해져 D의 2번을 찾는다. hit 8인데 위치 4~7의 layer 1
      Key는 D의 X1~X4 뒤에서 계산한 값이라 E의 것과 다르다.
    """
    _, fresh_k, fresh_token = run_request_e("sha256", enable_caching=False)
    result = {}
    for algo in ("sha256", "tokens_only"):
        hit, k, token = run_request_e(algo, enable_caching=True)
        diff = np.abs(k - fresh_k)  # (10, 32)
        result[algo] = WrongReuse(
            hit_tokens=hit,
            layer0_max_diff=float(diff[:, :FAKE_HEAD_DIM].max()),
            layer1_max_diff=float(diff[:, FAKE_HEAD_DIM:].max()),
            token=token,
            fresh_token=fresh_token,
        )
    return result


def builtin_hash_of_none(seeds: tuple[str, ...] = ("1", "2")) -> dict[str, tuple[int, int]]:
    """PYTHONHASHSEED를 바꿔 띄운 Python마다 (hash(None), hash("vllm"))를 잰다.

    Python 3.12부터 hash(None)은 seed와 상관없는 상수다. 문자열의 hash는 seed에 따라 바뀐다.
    예전 vLLM이 첫 block의 부모 자리에 None을 넣고 내장 hash()를 쓴 것이 문제가 된 까닭이다.
    """
    code = "print(hash(None), hash('vllm'))"
    result = {}
    for seed in seeds:
        out = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
        result[seed] = (int(out[0]), int(out[1]))
    return result
