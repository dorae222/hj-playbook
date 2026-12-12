"""radix tree로 prefix를 찾는 KV cache manager. scheduler가 vLLM식 `KVCacheManager` 자리에 그대로 끼워 쓴다.

scheduler 쪽에서 보면 하는 일은 앞 단계의 manager와 같다.

1. waiting 요청을 들일 때 앞 요청이 남긴 KV를 찾는다(`get_computed_blocks`).
2. 이번 step에 계산할 token의 자리를 준다(`allocate_slots`). 모자라면 None.
3. 끝났거나 선점된 요청의 자리를 돌려받는다(`free`).

다른 것은 KV를 남기고 찾는 방법이다.

- prefix를 찾을 때 block hash를 쓰지 않는다. 끝난 요청의 token 열을 KV 자리와 함께 radix tree에 넣고, 새 요청은 그 token을 따라
  내려가 찾는다. 여기서 page 하나가 vLLM의 block 하나다(page 크기 = block_size).
- 빈 자리가 모자라면 tree에서 잠기지 않은 leaf를 LRU로 통째로 지워 자리를 만든다. vLLM의 빈 block 줄 대신이다.
- hit한 요청은 마지막 node부터 root까지를 잠근다(lock_ref). 요청이 끝나면 tree에 넣은 뒤 잠금을 푼다.

짝이 되는 실제 코드: SGLang commit 9759145300115c5da65c24d0e8b9f43afbf5c413
https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/common.py#L441
(`release_kv_cache`: 끝난 요청을 tree에 넣고(checkpoint), tree가 가진 앞부분은 빼고 나머지 자리를 돌려주고, 잠금을 푼다)
https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/radix_cache.py#L536
(`_insert_cache`: tree에 이미 있던 구간의 자기 자리를 중복이라 돌려준다)
https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/managers/req.py#L1233
(`_compute_max_prefix_len`: 찾는 길이의 상한은 token 수 - 1)

실제 SGLang은 scheduler·요청 표(req_to_token_pool)·allocator·tree가 나뉘어 있고, chunked prefill 도중에도
tree에 넣는다(checkpoint). 여기서는 요청이 끝나거나 선점될 때만 넣는다.
"""

from __future__ import annotations

from mini_engine.kv_cache_manager import cdiv
from mini_engine.radix_cache import (
    RadixCache,
    SlotAllocator,
    TreeNode,
    page_aligned_len,
)
from mini_engine.request import Request


def extra_key_of(request: Request) -> str | None:
    """요청의 extra key. LoRA 이름과 cache_salt를 묶는다. 둘 다 없으면 None.

    예:
        >>> extra_key_of(Request("r", [1, 2], max_tokens=1, cache_salt="team-b"))
        'salt=team-b'
    """
    # 실제: RadixKey는 extra_key(LoRA id 등)와 cache_salt를 따로 들고 child key에 함께 묶는다(312줄).
    # 여기서는 둘을 글자 하나로 합친다. 다르면 다른 가지가 된다는 점은 같다.
    parts = []
    if request.lora is not None:
        parts.append(f"lora={request.lora[0]}")
    if request.cache_salt is not None:
        parts.append(f"salt={request.cache_salt}")
    return "/".join(parts) or None


class RadixKVCacheManager:
    """radix tree와 page allocator로 KV 자리를 나눠 주는 manager.

    Args:
        num_blocks: KV cache 전체의 page 수. 0번 page를 포함해 2 이상(앞 단계의 num_gpu_blocks와 같은 뜻).
        block_size: page 하나의 token 수(SGLang의 page 크기). 1 이상.
        enable_caching: False면 tree를 쓰지 않고 끝난 요청의 자리를 바로 돌려받는다.

    Attributes:
        tree: radix tree. 끝난 요청의 token과 KV 자리가 들어 있다.
        req_to_blocks: 요청 이름 → 그 요청이 쓰는 page 번호. 앞 page는 tree가 가진 hit page일 수 있다.
        evicted_block_ids: tree에서 지운 page 번호. 일어난 순서대로.

    불변식:
        - 빈 page 수 + tree가 가진 page 수 + 요청들만 가진 page 수 = num_blocks - 1.
        - 실행 중 요청이 hit한 node는 lock_ref > 0이라 지워지지 않는다.

    예(page 31개 = 자리 30 + 0번, page 크기 1):
        >>> m = RadixKVCacheManager(31, 1)
        >>> r = Request("A", list(range(10)), max_tokens=1)
        >>> m.get_computed_blocks(r), len(m.allocate_slots(r, 10)), m.num_free_blocks
        (([], 0), 10, 20)
    """

    def __init__(self, num_blocks: int, block_size: int, enable_caching: bool = True) -> None:
        if num_blocks < 2 or block_size < 1:
            raise ValueError("num_blocks는 2 이상, block_size는 1 이상이어야 한다")
        self.block_size = block_size
        self.enable_caching = enable_caching
        # 0번 page는 비워 두므로 나눠 줄 page는 num_blocks - 1개다.
        self.allocator = SlotAllocator(num_blocks - 1, block_size)
        self.tree = RadixCache(self.allocator, block_size)
        self.req_to_blocks: dict[str, list[int]] = {}
        self.evicted_block_ids: list[int] = []
        # get_computed_blocks가 찾은 마지막 node. allocate_slots가 받아 잠근다.
        self._pending_node: dict[str, TreeNode] = {}
        # 요청이 잠근 node와, 그 요청의 앞 page 가운데 tree가 가진 수.
        # 실제: req.lock과 req.kv.cache_protected_len.
        self._req_lock: dict[str, TreeNode] = {}
        self._num_tree_pages: dict[str, int] = {}

    @property
    def num_free_blocks(self) -> int:
        """지금 쓸 수 있는 page 수: 빈 page + tree에서 지울 수 있는 page."""
        # 앞 단계에서 hash가 남은 빈 block을 센 것과 같다. 꺼내면 지울 수 있으므로 센다.
        return len(self.allocator.free_pages) + self.tree.evictable_size // self.block_size

    def free_block_ids(self) -> list[int]:
        """빈 page 번호. 꺼내는 차례대로."""
        return list(self.allocator.free_pages)

    def get_block_ids(self, request_id: str) -> list[int]:
        """요청이 쓰는 page 번호. 없는 요청이면 빈 목록."""
        return list(self.req_to_blocks.get(request_id, []))

    def locked_node(self, request_id: str) -> TreeNode | None:
        """요청이 잠근 node. hit이 없었거나 없는 요청이면 None."""
        return self._req_lock.get(request_id)

    def attach_hasher(self, request: Request) -> None:
        """아무것도 하지 않는다. SGLang은 prefix를 찾을 때 block hash를 쓰지 않는다."""
        # engine이 앞 단계와 같이 부르므로 자리만 둔다.

    def get_computed_blocks(self, request: Request) -> tuple[list[int], int]:
        """waiting 요청의 앞 token을 tree에서 찾는다.

        Returns:
            (hit page 번호, hit token 수). token 수는 block_size의 배수이고 token 수 - 1을 넘지 않는다.

        예: tree에 A(S1~S8, A1 A2)가 있고 B(S1~S8, B1~B6)가 오면 hit 8 token.
        """
        if not self.enable_caching:
            return [], 0
        # 실제: max_prefix_len = input_len - 1. 마지막 token은 다음 token을 얻으려고 다시 계산한다.
        max_len = request.get_max_cache_hit_length()
        match = self.tree.match_prefix(request.all_token_ids[:max_len], extra_key_of(request))
        self._pending_node[request.request_id] = match.last_node
        return self.allocator.pages_of(match.slots), match.prefix_len

    def allocate_slots(
        self,
        request: Request,
        num_new_tokens: int,
        new_computed_blocks: list[int] | None = None,
        full_sequence_must_fit: bool = False,
    ) -> list[int] | None:
        """이번 step에 num_new_tokens개를 더 계산할 자리를 만들고 새로 꺼낸 page 번호를 돌려준다.

        Args:
            request: 자리를 받을 요청. num_computed_tokens는 hit을 빼고 이번 step 전 값.
            num_new_tokens: 이번 step에 계산할 token 수.
            new_computed_blocks: get_computed_blocks로 찾은 hit page. waiting 요청을 들일 때만 준다.
            full_sequence_must_fit: True면 요청의 token 전체가 들어갈 자리가 있어야 받는다.

        Returns:
            새로 꺼낸 page 번호. 모자라면 None이고 잠금도 되돌린다.
        """
        hits = new_computed_blocks or []
        node = self._pending_node.pop(request.request_id, None) if hits else None
        # 먼저 잠근다. 그래야 자리를 만들려고 지울 때 방금 찾은 hit이 지워지지 않는다.
        if node is not None:
            self.tree.inc_lock_ref(node)
        held = len(self.req_to_blocks.get(request.request_id, [])) + len(hits)
        need = request.num_computed_tokens + len(hits) * self.block_size + num_new_tokens
        check = max(request.num_tokens, need) if full_sequence_must_fit else need
        if cdiv(check, self.block_size) - held > self.num_free_blocks:
            if node is not None:
                self.tree.dec_lock_ref(node)
            return None
        new_pages = self._alloc_with_evict(max(cdiv(need, self.block_size) - held, 0))
        blocks = self.req_to_blocks.setdefault(request.request_id, [])
        if hits:
            blocks.extend(hits)
            assert node is not None
            self._req_lock[request.request_id] = node
            self._num_tree_pages[request.request_id] = len(hits)
        blocks.extend(new_pages)
        return new_pages

    def _alloc_with_evict(self, num_pages: int) -> list[int]:
        """빈 page가 모자라면 tree에서 leaf를 지워 채운 뒤 num_pages개를 꺼낸다."""
        short = num_pages - len(self.allocator.free_pages)
        if short > 0:
            # 실제: scheduler가 alloc 전에 tree_cache.evict(EvictParams(num_tokens=...))를 부른다.
            before = len(self.tree.evict_log)
            self.tree.evict(short * self.block_size)
            for ev in self.tree.evict_log[before:]:
                self.evicted_block_ids.extend(self.allocator.pages_of(ev.value))
        pages = self.allocator.alloc_pages(num_pages)
        # 앞에서 num_free_blocks로 세어 막았으므로 여기서는 모자라지 않는다.
        assert pages is not None
        return pages

    def free(self, request: Request) -> None:
        """요청의 자리를 돌려받는다. caching이 켜져 있으면 계산을 마친 꽉 찬 page를 먼저 tree에 넣는다.

        예: B(14 token, hit 8)가 끝나면 14 token을 넣는다. 앞 8 token은 이미 tree에 있으므로
            [B1~B6] leaf 하나만 새로 생기고, 돌려주는 page는 없다.
        """
        rid = request.request_id
        pages = self.req_to_blocks.pop(rid, [])
        node = self._req_lock.pop(rid, None)
        num_tree = self._num_tree_pages.pop(rid, 0)
        self._pending_node.pop(rid, None)
        to_free = pages
        if self.enable_caching:
            to_free = self._insert_finished(request, pages, num_tree)
        self.allocator.release_pages(to_free)
        # 넣은 뒤에 잠금을 푼다. 실제 release_kv_cache도 checkpoint → free → unlock 차례다.
        if node is not None:
            self.tree.dec_lock_ref(node)

    def _insert_finished(self, request: Request, pages: list[int], num_tree: int) -> list[int]:
        """계산을 마친 꽉 찬 page를 tree에 넣고, 돌려줄 page(중복과 덜 찬 끝 page)를 돌려준다."""
        bs = self.block_size
        # KV가 적힌 token만 넣는다. 마지막에 sample한 token은 아직 KV가 없다.
        n = page_aligned_len(min(request.num_computed_tokens, len(pages) * bs), bs)
        slots = self.allocator.slots_of(pages[: n // bs])
        prefix_len = self.tree.insert(request.all_token_ids[:n], slots, extra_key_of(request))
        # [num_tree, prefix_len): tree에 이미 같은 token이 있었다. 이 요청의 page는 중복이다.
        # [n, 끝): page가 덜 차서 tree에 넣지 않았다.
        return pages[num_tree : prefix_len // bs] + pages[n // bs :]
