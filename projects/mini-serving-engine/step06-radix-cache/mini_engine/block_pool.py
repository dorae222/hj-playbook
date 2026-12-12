"""block pool: 빈 block을 한 줄로 세워 앞에서 꺼내 주고, 돌려받은 block을 hash 유무로 앞뒤에 붙인다.

block pool은 KV cache의 block 전체를 처음에 만들어 두고 다음 세 가지를 한다.

1. 빈 block의 줄(free block queue)에서 앞의 block을 꺼내 준다(`get_new_blocks`). 꺼낸 block에
   hash가 남아 있으면 hash 표에서 지운다. 이를 eviction이라 한다.
2. 돌려받은 block의 `ref_cnt`를 1 내리고, 0이 된 block을 hash가 없으면 줄 앞에, 있으면 줄 뒤에
   붙인다(`free_blocks`). 그래서 hash가 있는 block 가운데서는 오래전에 돌아온 block부터 나간다.
3. 꽉 찬 block에 block hash를 붙여 hash 표에 넣는다(`cache_full_blocks`). 다른 요청이 같은 hash를
   찾으면 그 block을 줄에서 빼 함께 쓴다(`touch`). 이를 prefix cache hit이라 한다.

block 0은 따로 빼 두는 null block이라 요청에게 주지 않는다.

짝이 되는 실제 코드: vLLM `BlockPool`, `FreeKVCacheBlockQueue`, `KVCacheBlock`
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/block_pool.py#L107
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/block_pool.py#L702
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/block_pool.py#L809
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/block_pool.py#L833
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_utils.py#L248

이 단계(step05)에서 바뀐 것은 hash의 타입뿐이다. 앞 단계의 Python 정수 hash 대신 sha256의 32바이트를 쓴다.

실제 vLLM은 같은 hash의 block을 여러 개 함께 두고(`BlockHashToBlockMap`), hash 뒤에 KV cache group id를
붙여 표의 key로 쓰고, KV cache event와 통계를 모은다. 여기서는 hash 하나에 block 하나만 두고 group id와
event는 뺐다.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from mini_engine.kv_cache_utils import BlockHash

# null block의 id. 실제: BlockPool.__init__이 free_block_queue.popleft()로 0번을 꺼내 null_block으로 둔다.
NULL_BLOCK_ID = 0


@dataclass(eq=False)
class KVCacheBlock:
    """KV cache block 하나의 상태.

    Attributes:
        block_id: block 번호. 0 이상, block 수 미만.
        ref_cnt: 이 block을 지금 쓰는 요청 수. 0이면 빈 block 줄에 있다.
        block_hash: 꽉 찬 block이면 그 block과 앞 block들의 token으로 만든 값. 아니면 None.
        prev_free, next_free: 빈 block 줄에서 앞뒤 block. 줄에 없으면 None.

    eq=False: block은 번호가 같아도 객체로 구분한다(줄에서 빼는 일이 객체를 기준으로 한다).
    """

    block_id: int
    ref_cnt: int = 0
    block_hash: BlockHash | None = None
    prev_free: KVCacheBlock | None = None
    next_free: KVCacheBlock | None = None


class FreeKVCacheBlockQueue:
    """빈 block의 줄. 이중 연결 목록이라 앞, 뒤, 가운데 어디서든 block 하나를 O(1)에 빼고 넣는다.

    가운데에서 빼는 일은 prefix cache hit 때 일어난다. hit한 block은 줄 가운데 어디에 있든 바로 뺀다.

    Args:
        blocks: 처음 줄에 세울 block. 이 순서대로 선다.

    예:
        >>> blocks = [KVCacheBlock(i) for i in range(4)]
        >>> q = FreeKVCacheBlockQueue(blocks)
        >>> q.remove(blocks[2]); q.block_ids()
        [0, 1, 3]
    """

    def __init__(self, blocks: Iterable[KVCacheBlock]) -> None:
        # 앞뒤 끝에 가짜 block을 두면 줄이 비어 있을 때도 앞뒤 포인터가 늘 있다.
        # 실제: fake_free_list_head, fake_free_list_tail.
        self._head = KVCacheBlock(-1)
        self._tail = KVCacheBlock(-1)
        self._head.next_free = self._tail
        self._tail.prev_free = self._head
        self.num_free_blocks = 0
        self.append_n(list(blocks))

    def _insert_before(self, anchor: KVCacheBlock, block: KVCacheBlock) -> None:
        """block을 anchor 바로 앞에 끼운다."""
        prev = anchor.prev_free
        assert prev is not None
        prev.next_free, block.prev_free = block, prev
        block.next_free, anchor.prev_free = anchor, block
        self.num_free_blocks += 1

    def remove(self, block: KVCacheBlock) -> None:
        """줄의 어디에 있든 block을 뺀다. prefix cache hit한 block을 꺼낼 때 쓴다."""
        if block.prev_free is None or block.next_free is None:
            raise RuntimeError(f"block {block.block_id}는 빈 block 줄에 없다")
        # 앞뒤 block이 서로를 가리키게 이으면 block이 줄에서 빠진다.
        block.prev_free.next_free = block.next_free
        block.next_free.prev_free = block.prev_free
        block.prev_free = block.next_free = None
        self.num_free_blocks -= 1

    def popleft_n(self, n: int) -> list[KVCacheBlock]:
        """줄의 앞에서 block n개를 꺼낸다. 새 block을 나눠 줄 때 쓴다."""
        if n > self.num_free_blocks:
            raise ValueError(f"빈 block {self.num_free_blocks}개에서 {n}개를 꺼낼 수 없다")
        out = []
        for _ in range(n):
            first = self._head.next_free
            assert first is not None
            self.remove(first)
            out.append(first)
        return out

    def prepend_n(self, blocks: list[KVCacheBlock]) -> None:
        """blocks를 이 순서 그대로 줄의 앞에 붙인다. blocks[0]이 맨 앞이 된다."""
        # 뒤 block부터 맨 앞에 끼우면 blocks[0]이 마지막에 맨 앞으로 온다.
        for block in reversed(blocks):
            first = self._head.next_free
            assert first is not None
            self._insert_before(first, block)

    def append_n(self, blocks: list[KVCacheBlock]) -> None:
        """blocks를 이 순서 그대로 줄의 뒤에 붙인다. blocks[-1]이 맨 뒤가 된다."""
        for block in blocks:
            self._insert_before(self._tail, block)

    def block_ids(self) -> list[int]:
        """앞에서부터 줄에 선 block id. 예제의 표를 그릴 때 쓴다."""
        ids = []
        node = self._head.next_free
        # 가짜 꼬리에 닿을 때까지 앞에서 뒤로 걷는다.
        while node is not None and node is not self._tail:
            ids.append(node.block_id)
            node = node.next_free
        return ids


class BlockPool:
    """block 전체를 만들어 두고 나눠 주고 돌려받는 pool.

    Args:
        num_gpu_blocks: block 수(null block 포함). 2 이상.
        enable_caching: prefix caching을 켤지. 끄면 block에 hash를 붙이지 않는다.

    불변식:
        - null block(0번)은 줄에 없고 요청에게 가지 않는다.
        - 빈 block 줄의 block은 모두 ref_cnt == 0이다.
        - hash 표의 block은 모두 block_hash가 그 key와 같다.

    예(ei 예제: block 8개, 1~7번을 나눠 준다):
        >>> pool = BlockPool(8)
        >>> [b.block_id for b in pool.get_new_blocks(3)]
        [1, 2, 3]
        >>> pool.free_block_queue.block_ids()
        [4, 5, 6, 7]
    """

    def __init__(self, num_gpu_blocks: int, enable_caching: bool = True) -> None:
        if num_gpu_blocks < 2:
            raise ValueError("num_gpu_blocks는 null block을 빼고도 하나가 남게 2 이상이어야 한다")
        self.num_gpu_blocks = num_gpu_blocks
        self.enable_caching = enable_caching
        self.blocks = [KVCacheBlock(i) for i in range(num_gpu_blocks)]
        self.free_block_queue = FreeKVCacheBlockQueue(self.blocks)
        # 0번을 꺼내 null block으로 둔다. 실제 vLLM은 이 block을 자리 맞춤용으로 쓴다.
        self.null_block = self.free_block_queue.popleft_n(1)[0]
        # block hash → block. 실제: BlockHashToBlockMap(같은 hash에 block 여러 개).
        self.cached_block_hash_to_block: dict[BlockHash, KVCacheBlock] = {}
        # 이 pool이 내보낸(eviction) block id. 일어난 순서대로. 예제의 표를 그릴 때 쓴다.
        # 실제: KV cache event(BlockRemoved)와 PrefixCacheStats가 이 일을 맡는다.
        self.evicted_block_ids: list[int] = []

    def get_num_free_blocks(self) -> int:
        """빈 block 줄의 길이. hash가 남은 block도 센다(꺼내면 내보낼 수 있으므로)."""
        return self.free_block_queue.num_free_blocks

    def get_cached_block(self, block_hash: BlockHash) -> KVCacheBlock | None:
        """hash 표에서 block을 찾는다. 없으면 None."""
        return self.cached_block_hash_to_block.get(block_hash)

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        """줄의 앞에서 block num_blocks개를 꺼내 준다. hash가 남은 block은 hash 표에서 지운다.

        Returns:
            꺼낸 block. 모두 ref_cnt == 1, block_hash is None.

        Raises:
            ValueError: 빈 block이 모자라면. 부르는 쪽이 먼저 세어 막는다.
        """
        ret = self.free_block_queue.popleft_n(num_blocks)
        for block in ret:
            # 남은 내용이 있는 block이면 이제 다른 요청이 덮어쓰므로 찾지 못하게 지운다.
            if block.block_hash is not None:
                self._maybe_evict_cached_block(block)
            block.ref_cnt = 1
        return ret

    def _maybe_evict_cached_block(self, block: KVCacheBlock) -> None:
        """block의 hash를 표에서 지우고 block_hash를 비운다(eviction)."""
        assert block.block_hash is not None
        # 같은 hash가 다른 block을 가리키고 있으면 표는 건드리지 않는다.
        if self.cached_block_hash_to_block.get(block.block_hash) is block:
            del self.cached_block_hash_to_block[block.block_hash]
        block.block_hash = None
        self.evicted_block_ids.append(block.block_id)

    def touch(self, blocks: list[KVCacheBlock]) -> None:
        """prefix cache hit한 block을 함께 쓰게 ref_cnt를 올린다. 빈 줄에 있던 block은 줄에서 뺀다."""
        for block in blocks:
            # ref_cnt가 0이면 빈 block 줄에 서 있다. 다른 요청이 꺼내 가지 못하게 뺀다.
            if block.ref_cnt == 0:
                self.free_block_queue.remove(block)
            block.ref_cnt += 1

    def free_blocks(self, ordered_blocks: list[KVCacheBlock]) -> None:
        """block을 돌려받는다. ordered_blocks의 앞 block이 먼저 내보내질 자리에 선다.

        ref_cnt가 0이 된 block 가운데 hash가 없으면 줄 앞에(가장 먼저 다시 나간다),
        hash가 있으면 줄 뒤에(다음 요청이 찾을 때까지 남는다) 붙인다.

        예: A가 [1, 2, 3]을 들고 있었고 1·2에만 hash가 있으면, [3, 2, 1] 차례로 넘겨받아
            3은 줄 앞, 2·1은 이 차례로 줄 뒤에 선다.
        """
        evict_first, evict_last = [], []
        for block in ordered_blocks:
            block.ref_cnt -= 1
            # 다른 요청이 아직 쓰면 줄에 넣지 않는다.
            if block.ref_cnt > 0:
                continue
            # hash가 없으면 누구도 찾지 못하니 먼저 다시 나가게 한다.
            if block.block_hash is None:
                evict_first.append(block)
            else:
                evict_last.append(block)
        self.free_block_queue.prepend_n(evict_first)
        self.free_block_queue.append_n(evict_last)

    def cache_full_blocks(self, blocks: list[KVCacheBlock], block_hashes: list[BlockHash]) -> None:
        """꽉 찬 block에 hash를 붙여 hash 표에 넣는다. blocks와 block_hashes는 앞에서부터 짝이다.

        이미 hash가 붙은 block(앞 step에 넣었거나 hit한 block)은 건너뛴다.
        """
        if not self.enable_caching:
            return
        for block, block_hash in zip(blocks, block_hashes, strict=False):
            if block.block_hash is not None:
                continue
            block.block_hash = block_hash
            # 실제: 같은 hash의 block이 이미 있어도 함께 넣는다. 여기서는 먼저 들어온 block만 찾게 둔다.
            self.cached_block_hash_to_block.setdefault(block_hash, block)

    def cached_block_ids(self) -> list[int]:
        """hash가 붙은 block id(번호 순). 예제의 상태 표를 그릴 때 쓴다."""
        return sorted(b.block_id for b in self.blocks if b.block_hash is not None)
