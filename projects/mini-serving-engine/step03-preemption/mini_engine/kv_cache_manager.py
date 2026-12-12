"""KV cache manager: KV cache를 token 몇 개씩 묶은 block 단위로 요청에게 나눠 주고 돌려받는다.

GPU 메모리의 KV cache는 크기가 같은 block N개로 나뉜다. block 하나에는 token block_size개의
Key·Value가 들어간다. 요청은 token이 늘어날 때마다 block을 하나씩 더 받는다.

    요청이 들고 있어야 할 block 수 = ceil(계산을 마칠 token 수 / block_size)

빈 token 자리가 남아 있어도, 새 block이 필요한 요청이 빈 block 수보다 많으면 모자란다.
block은 요청 하나에게만 주기 때문이다. 이때 scheduler가 요청 하나를 내보내(선점) block을 돌려받는다.

짝이 되는 실제 코드: vLLM `KVCacheManager.allocate_slots`, `KVCacheManager.free`,
`SingleTypeKVCacheManager.free`, `BlockPool.free_blocks`
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_manager.py#L428
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_manager.py#L710
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/single_type_kv_cache_manager.py#L743
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/block_pool.py#L833

실제 vLLM은 block을 `KVCacheBlock` 객체로 두고, 빈 block을 이중 연결 목록으로 잇고, 꽉 찬 block의
내용을 hash로 기억해(prefix caching) 다른 요청이 다시 쓰게 한다. layer 종류가 여럿이면 종류마다
manager를 따로 둔다. 여기서는 block id(정수)와 deque 하나만 쓰고 prefix caching은 없다.
prefix caching과 null block은 다음 단계(block pool)에서 더한다.
"""

from __future__ import annotations

from collections import deque

from mini_engine.request import Request


def cdiv(a: int, b: int) -> int:
    """올림 나눗셈. token a개를 block 하나에 b개씩 담을 때 드는 block 수.

    예:
        >>> cdiv(9, 4), cdiv(8, 4), cdiv(0, 4)
        (3, 2, 0)
    """
    # 음수 나눗셈의 내림을 이용한 올림: -(-9 // 4) = -(-3) = 3.
    return -(-a // b)


class KVCacheManager:
    """block id를 요청에게 나눠 주고 돌려받는 manager.

    Args:
        num_blocks: KV cache 전체의 block 수. 1 이상.
        block_size: block 하나에 들어가는 token 수. 1 이상.

    불변식:
        - 빈 block 수 + 요청들이 들고 있는 block 수 = num_blocks.
        - block 하나는 한 요청만 들고 있다(prefix caching이 없으므로 나눠 쓰지 않는다).
        - 요청이 들고 있는 block 수 = ceil(그 요청이 계산을 마쳤거나 이번 step에 계산할 token 수 / block_size).

    예(글의 예제, block 10개, block 하나에 token 4개):
        >>> m = KVCacheManager(10, 4)
        >>> r = Request("A", [1, 2, 3, 4, 5], max_tokens=1)
        >>> m.allocate_slots(r, 5)
        [0, 1]
        >>> m.num_free_blocks
        8
    """

    def __init__(self, num_blocks: int, block_size: int) -> None:
        if num_blocks < 1 or block_size < 1:
            raise ValueError("num_blocks와 block_size는 1 이상이어야 한다")
        self.num_blocks = num_blocks
        self.block_size = block_size
        # 빈 block id의 줄. 새 block은 앞에서 꺼낸다. 처음에는 0, 1, 2, ... 순서다.
        # 실제: block 0은 null block으로 따로 빼 두어 빈 block은 1부터다. 여기서는 0부터 쓴다.
        self.free_block_queue: deque[int] = deque(range(num_blocks))
        # 요청 이름 → 그 요청이 들고 있는 block id. 앞에서부터 token 0~(block_size-1), block_size~ ... 자리다.
        self.req_to_blocks: dict[str, list[int]] = {}

    @property
    def num_free_blocks(self) -> int:
        """지금 빈 block 수."""
        return len(self.free_block_queue)

    def get_block_ids(self, request_id: str) -> list[int]:
        """요청이 들고 있는 block id 목록(복사본). 없는 요청이면 빈 목록."""
        return list(self.req_to_blocks.get(request_id, []))

    def allocate_slots(
        self, request: Request, num_new_tokens: int, full_sequence_must_fit: bool = False
    ) -> list[int] | None:
        """이번 step에 num_new_tokens개를 더 계산할 자리를 만들고, 새로 준 block id를 돌려준다.

        Args:
            request: 자리를 받을 요청. num_computed_tokens는 이번 step 전 값이다.
            num_new_tokens: 이번 step에 계산할 token 수. 1 이상.
            full_sequence_must_fit: True면 요청의 token 전체(num_tokens)가 들어갈 block이 남아 있어야
                받는다. waiting 요청을 처음 들일 때 scheduler가 켠다.

        Returns:
            새로 준 block id 목록(이미 넉넉하면 빈 목록). 빈 block이 모자라면 None이고, 이때 아무것도
            바꾸지 않는다.

        예: block 4, 요청이 token 8개를 계산했고 block 2개를 들고 있으면, 1 token을 더 계산할 때
            block 하나를 더 준다(9 token → block 3개).
        """
        held = self.req_to_blocks.get(request.request_id, [])
        # 이번 step이 끝나면 KV cache에 들어 있을 token 수.
        num_tokens_need_slot = request.num_computed_tokens + num_new_tokens
        if full_sequence_must_fit:
            # 요청 전체가 들어갈 block이 있는지 먼저 본다. 지금 받는 수는 이번 step 몫뿐이다.
            # 실제: scheduler_reserve_full_isl(기본 True)일 때 scheduler가 이 값을 켜서 부른다(scheduler.py 1596줄).
            full_blocks = cdiv(max(request.num_tokens, num_tokens_need_slot), self.block_size)
            if full_blocks - len(held) > self.num_free_blocks:
                return None
        num_new_blocks = cdiv(num_tokens_need_slot, self.block_size) - len(held)
        # 실제: watermark만큼 block을 남겨 두는 규칙이 있지만 기본값이 0이라 여기서는 뺐다.
        if num_new_blocks > self.num_free_blocks:
            return None
        # 빈 block 줄의 앞에서 필요한 만큼 꺼낸다.
        new_blocks = [self.free_block_queue.popleft() for _ in range(max(num_new_blocks, 0))]
        self.req_to_blocks.setdefault(request.request_id, []).extend(new_blocks)
        return new_blocks

    def free(self, request: Request) -> None:
        """요청이 들고 있던 block을 모두 돌려받는다. 요청이 끝나거나 선점될 때 부른다.

        돌려받은 block은 빈 block 줄의 앞에 놓는다. 요청의 뒤 block이 맨 앞에 온다.
        그래서 바로 다음에 block을 원하는 요청이 방금 돌려받은 block을 가져간다.

        예: 요청이 [0, 2, 8]을 들고 있었고 빈 줄이 비어 있었으면, 돌려받은 뒤 빈 줄은 [8, 2, 0]이다.
        """
        blocks = self.req_to_blocks.pop(request.request_id, [])
        # 실제: 뒤 block부터 돌려주고(reversed), hash가 없는 block은 빈 줄의 앞에 넣는다(prepend_n).
        # prefix caching이 없는 이 단계에서는 모든 block이 hash가 없으므로 모두 앞으로 간다.
        # extendleft는 넣는 순서의 반대로 쌓이므로, 앞 block부터 넣으면 뒤 block이 맨 앞에 온다.
        self.free_block_queue.extendleft(blocks)
