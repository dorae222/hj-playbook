"""KV cache manager: 요청마다 block 목록을 들고, block pool에서 block을 받고 돌려준다.

block을 나눠 주는 계산은 앞 단계와 같다.

    요청이 들고 있어야 할 block 수 = ceil(계산을 마칠 token 수 / block_size)

앞 단계(step04)에서 더한 것은 두 가지다.

1. block 자체의 순서는 `BlockPool`이 정한다. 새 block은 빈 block 줄의 앞에서 꺼내고, 끝난 요청의 block은
   끝 block부터 거꾸로 넘겨 hash가 없으면 줄 앞에, 있으면 줄 뒤에 붙인다.
2. waiting 요청을 들일 때 앞 요청이 남긴 block을 hash로 찾는다(`get_computed_blocks`). 찾은 block은
   그 token의 계산을 건너뛴다(prefix cache hit).

이 단계(step05)에서는 hit 찾기를 실제 코드의 모양으로 바꿨다.

- hash는 요청이 든 `request.block_hashes`를 쓴다. 부를 때마다 처음부터 다시 만들지 않는다.
- 찾는 길이의 상한은 token 수 - 1이고(마지막 token은 logits를 얻으려고 다시 계산한다), 상한 // block_size
  개의 hash만 앞에서부터 찾다가 처음 표에 없는 hash에서 멈춘다(`find_longest_cache_hit`).
  그래서 hit은 언제나 block_size의 배수다. 실제 vLLM에서 이것은 모든 layer가 같은 attention을 쓰는
  모델(KV cache group이 하나)일 때의 이야기다.

짝이 되는 실제 코드: vLLM `KVCacheManager.get_computed_blocks`, `allocate_slots`, `free`,
`SingleTypeKVCacheManager.free`, `FullAttentionManager.find_longest_cache_hit`
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_manager.py#L315
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_manager.py#L428
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_manager.py#L710
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/single_type_kv_cache_manager.py#L743
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/single_type_kv_cache_manager.py#L899
(hash를 찾는 줄: 같은 파일 943줄 `itertools.islice(full_block_hashes, max_length // block_size)`)

실제 vLLM은 layer 종류(full attention, sliding window, Mamba)마다 manager를 따로 두고 coordinator가
묶는다. 여기서는 full attention 하나만 두고 manager와 coordinator를 이 클래스 하나로 합쳤다.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

from mini_engine.block_pool import BlockPool, KVCacheBlock
from mini_engine.kv_cache_utils import (
    DEFAULT_HASH_ALGO,
    BlockHash,
    HashAlgo,
    get_request_block_hasher,
)
from mini_engine.request import Request


def cdiv(a: int, b: int) -> int:
    """올림 나눗셈. token a개를 block 하나에 b개씩 담을 때 드는 block 수.

    예:
        >>> cdiv(9, 4), cdiv(8, 4), cdiv(0, 4)
        (3, 2, 0)
    """
    # 음수 나눗셈의 내림을 이용한 올림: -(-9 // 4) = -(-3) = 3.
    return -(-a // b)


@dataclass
class HitProbe:
    """hit을 찾을 때 hash 하나를 표에서 찾아본 결과.

    Attributes:
        block_hash: 찾아본 hash(32바이트).
        block_id: 찾은 block id. 표에 없으면 None이고, 거기서 멈췄다.
    """

    block_hash: BlockHash
    block_id: int | None


def find_longest_cache_hit(
    block_hashes: list[BlockHash], max_length: int, block_size: int, block_pool: BlockPool
) -> tuple[list[KVCacheBlock], list[HitProbe]]:
    """앞 block부터 hash를 표에서 찾다가 처음 없는 곳에서 멈춘다.

    Args:
        block_hashes: 요청의 꽉 찬 block hash. 앞에서부터.
        max_length: 찾는 길이의 상한(token 수). 보통 token 수 - 1.
        block_size: block 하나의 token 수.
        block_pool: hash 표를 든 block pool.

    Returns:
        (찾은 block, 찾아본 기록). 찾은 token 수 = len(찾은 block) * block_size.

    예(글의 B, 14 token, C가 2번을 가져간 뒤): 상한 13 → hash 3개까지 찾아보는데, 첫째가 block 1이고
    둘째가 표에 없어 멈춘다. 찾은 block [1], 찾아본 기록 2개.
    """
    hits: list[KVCacheBlock] = []
    probes: list[HitProbe] = []
    # 상한을 block_size로 나눈 몫만큼만 찾아본다. 실제: islice(full_block_hashes, max_length // block_size).
    for block_hash in itertools.islice(block_hashes, max_length // block_size):
        block = block_pool.get_cached_block(block_hash)
        probes.append(HitProbe(block_hash, None if block is None else block.block_id))
        # 처음 없는 곳에서 멈춘다. hit은 처음부터 끊김 없이 이어져야 num_computed_tokens 하나로 센다.
        if block is None:
            break
        hits.append(block)
    return hits, probes


class KVCacheManager:
    """요청마다 block 목록을 들고 block pool에서 block을 받고 돌려주는 manager.

    Args:
        num_blocks: KV cache 전체의 block 수. null block을 포함해 2 이상.
        block_size: block 하나에 들어가는 token 수. 1 이상.
        enable_caching: prefix caching을 켤지. 실제 vLLM 기본은 켬.
        hash_algo: block hash 방식. 기본 "sha256"(실제 기본값). "tokens_only"는 비교용이다.

    Attributes:
        free_tail_first: 끝난 요청의 block을 끝 block부터 넘길지. 실제 vLLM은 늘 True다. 글의
            "앞에서부터 돌려받았다면" 비교를 돌리려고 둔 값이다.

    불변식:
        - 빈 block 수 + 요청들이 들고 있는 서로 다른 block 수 + 1(null block) = num_blocks.
        - 요청이 들고 있는 block 수 = ceil(그 요청이 계산을 마쳤거나 이번 step에 계산할 token 수 / block_size).

    예(block 8개, block 하나에 token 4개):
        >>> m = KVCacheManager(8, 4)
        >>> r = Request("A", list(range(10)), max_tokens=1)
        >>> m.allocate_slots(r, 10)
        [1, 2, 3]
    """

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        enable_caching: bool = True,
        hash_algo: HashAlgo = DEFAULT_HASH_ALGO,
    ) -> None:
        if block_size < 1:
            raise ValueError("block_size는 1 이상이어야 한다")
        self.block_size = block_size
        self.enable_caching = enable_caching
        # 요청에 붙일 hash 함수. 실제: EngineCore가 만들어 Request를 만들 때 넘긴다.
        self.request_block_hasher = get_request_block_hasher(block_size, hash_algo)
        self.block_pool = BlockPool(num_blocks, enable_caching)
        # 요청 이름 → 그 요청의 block. 앞에서부터 token 0~(block_size-1), block_size~ ... 자리다.
        self.req_to_blocks: dict[str, list[KVCacheBlock]] = {}
        self.free_tail_first = True

    @property
    def num_free_blocks(self) -> int:
        """지금 빈 block 수(hash가 남은 block 포함, null block 제외)."""
        return self.block_pool.get_num_free_blocks()

    @property
    def evicted_block_ids(self) -> list[int]:
        """내보낸 block id. 일어난 순서대로. RadixKVCacheManager와 같은 이름으로 읽게 둔다."""
        return self.block_pool.evicted_block_ids

    def free_block_ids(self) -> list[int]:
        """빈 block 줄의 block id. 앞에서부터(먼저 꺼내지는 차례)."""
        return self.block_pool.free_block_queue.block_ids()

    def get_block_ids(self, request_id: str) -> list[int]:
        """요청이 들고 있는 block id 목록. 없는 요청이면 빈 목록."""
        return [b.block_id for b in self.req_to_blocks.get(request_id, [])]

    def get_computed_blocks(self, request: Request) -> tuple[list[KVCacheBlock], int]:
        """waiting 요청의 앞 token을 담은 block을 hash 표에서 찾는다.

        Returns:
            (찾은 block, 그 token 수). token 수는 block_size의 배수다. 못 찾으면 ([], 0).

        예: B의 첫 4 token block만 표에 남아 있으면 ([block 1], 4).
        """
        hits, _ = self.probe_cache_hit(request)
        return hits, len(hits) * self.block_size

    def probe_cache_hit(self, request: Request) -> tuple[list[KVCacheBlock], list[HitProbe]]:
        """get_computed_blocks와 같이 찾되, hash마다 찾아본 기록도 돌려준다. 예제를 보일 때 쓴다."""
        if not self.enable_caching:
            return [], []
        self.attach_hasher(request)
        # 모든 token을 찾아도 마지막 token은 logits를 얻으려고 다시 계산한다.
        max_length = request.get_max_cache_hit_length()
        return find_longest_cache_hit(
            request.block_hashes, max_length, self.block_size, self.block_pool
        )

    def attach_hasher(self, request: Request) -> None:
        """요청에 hash 함수가 없으면 붙여 block_hashes를 만든다."""
        # 실제: 요청이 engine에 들어올 때 이미 붙어 있다. 여기서는 manager만 따로 쓰는 테스트도 돌게 한다.
        request.set_block_hasher(self.request_block_hasher)

    def _num_blocks_from_pool(
        self, request: Request, num_tokens: int, new_computed: list[KVCacheBlock]
    ) -> int:
        """num_tokens까지 담으려면 빈 block 줄에서 빠질 block 수.

        새로 꺼낼 block에 더해, hit한 block 가운데 빈 줄에 서 있던 것(ref_cnt 0)도 줄에서 빠지므로 센다.
        """
        held = len(self.req_to_blocks.get(request.request_id, []))
        num_new = cdiv(num_tokens, self.block_size) - held - len(new_computed)
        num_evictable_hits = sum(1 for b in new_computed if b.ref_cnt == 0)
        return max(num_new, 0) + num_evictable_hits

    def allocate_slots(
        self,
        request: Request,
        num_new_tokens: int,
        new_computed_blocks: list[KVCacheBlock] | None = None,
        full_sequence_must_fit: bool = False,
    ) -> list[int] | None:
        """이번 step에 num_new_tokens개를 더 계산할 자리를 만들고, 새로 꺼낸 block id를 돌려준다.

        Args:
            request: 자리를 받을 요청. num_computed_tokens는 이번 step 전 값이다(hit은 빼고).
            num_new_tokens: 이번 step에 계산할 token 수. 1 이상.
            new_computed_blocks: get_computed_blocks로 찾은 block. waiting 요청을 들일 때만 준다.
            full_sequence_must_fit: True면 요청의 token 전체가 들어갈 block이 남아 있어야 받는다.

        Returns:
            빈 줄의 앞에서 새로 꺼낸 block id(hit block은 빼고). 모자라면 None이고 아무것도 바꾸지 않는다.

        예: B(14 token)가 block 1을 hit하면 hit 4 token + 새로 계산할 10 token에 block 3개를 새로 꺼낸다.
        """
        hits = new_computed_blocks or []
        num_computed = request.num_computed_tokens + len(hits) * self.block_size
        num_tokens_need_slot = num_computed + num_new_tokens
        if full_sequence_must_fit:
            # 실제: scheduler_reserve_full_isl(기본 True)일 때 scheduler가 켜서 부른다(scheduler.py 1596줄).
            full_len = max(request.num_tokens, num_tokens_need_slot)
            if self._num_blocks_from_pool(request, full_len, hits) > self.num_free_blocks:
                return None
        # 실제: watermark만큼 block을 남겨 두는 규칙이 있지만 기본값이 0이라 뺐다.
        if self._num_blocks_from_pool(request, num_tokens_need_slot, hits) > self.num_free_blocks:
            return None
        # hit한 block을 먼저 줄에서 뺀다. 새 block을 먼저 꺼내면 hit한 block이 꺼내져 내보내질 수 있다.
        self.block_pool.touch(hits)
        blocks = self.req_to_blocks.setdefault(request.request_id, [])
        blocks.extend(hits)
        num_new = cdiv(num_tokens_need_slot, self.block_size) - len(blocks)
        new_blocks = self.block_pool.get_new_blocks(max(num_new, 0))
        blocks.extend(new_blocks)
        self._cache_full_blocks(request, num_tokens_need_slot)
        return [b.block_id for b in new_blocks]

    def _cache_full_blocks(self, request: Request, num_tokens: int) -> None:
        """이번 step이 끝나면 꽉 차는 block에 hash를 붙인다."""
        if not self.enable_caching:
            return
        self.attach_hasher(request)
        # 실제: allocate_slots 끝에서 cache_blocks(request, num_tokens_to_cache)를 부른다.
        num_full = min(num_tokens, request.num_tokens) // self.block_size
        hashes = request.block_hashes[:num_full]
        self.block_pool.cache_full_blocks(self.req_to_blocks[request.request_id], hashes)

    def free(self, request: Request) -> None:
        """요청이 들고 있던 block을 모두 돌려준다. 요청이 끝나거나 선점될 때 부른다.

        끝 block부터 넘겨 같은 prefix 안에서는 끝 block이 먼저 내보내지게 한다.

        예: A가 [1, 2, 3]을 들고 있었으면 3, 2, 1 차례로 넘긴다.
        """
        blocks = self.req_to_blocks.pop(request.request_id, [])
        # 실제: "so that the tail blocks are freed first"(single_type_kv_cache_manager.py 751줄 위 주석).
        ordered = list(reversed(blocks)) if self.free_tail_first else blocks
        self.block_pool.free_blocks(ordered)
