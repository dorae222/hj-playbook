"""KV cache의 크기를 세고, block 단위로 나눠 주고 돌려받는 규칙을 작게 옮긴다.

이 파일이 다루는 것
1. token 하나의 KV cache byte 수와, 남은 메모리에 요청이 몇 개 들어가는지(`kv_bytes_per_token`,
   `requests_that_fit`).
2. PagedAttention의 block 관리: 빈 block 줄(free queue)에서 앞의 block을 꺼내 주고, 끝난 요청의
   block을 줄 앞에 돌려 붙인다(`BlockPool`, `KVCacheManager`). block table과 slot mapping도 낸다.
3. 요청마다 최대 길이만큼 연속으로 잡아 두는 방식과 block 단위로 주는 방식의 빈자리 비교(`fill_ratio`).
4. 기동 때 warmup 뒤 남은 메모리를 block 단위로 내려 KV cache token 수를 정하는 계산(`kv_cache_tokens`),
   GPU 기동 로그의 block 수를 token 수와 GiB로 바꾸는 계산(`blocks_to_tokens_gib`).

짝이 되는 실제 코드(vLLM v0.34.0)
- BlockPool.get_new_blocks, free_blocks: vllm/v1/core/block_pool.py
  https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/block_pool.py
- FreeKVCacheBlockQueue: vllm/v1/core/kv_cache_utils.py
- allocate_new_blocks, free: vllm/v1/core/single_type_kv_cache_manager.py
- slot 번호 계산: vllm/v1/worker/gpu/block_table.py
- KV cache 크기 로그("GPU KV cache size", "Maximum concurrency"): vllm/v1/core/kv_cache_utils.py
- 논문: Kwon 외, "Efficient Memory Management for Large Language Model Serving with PagedAttention"(SOSP 2023)

실제와 다르게 줄인 것
- 실제: block에 hash를 붙여 같은 prefix를 여러 요청이 함께 쓴다(prefix caching). 여기서는 빼서 ref_cnt가 0 아니면 1이다.
- 실제: free queue는 이중 연결 목록이라 가운데의 block도 O(1)에 뺀다. 여기서는 deque로 앞뒤만 쓴다.
- 실제: layer 종류(full attention, sliding window)마다 manager가 따로 있다. 여기서는 하나뿐이다.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field

# null block의 번호. 실제: BlockPool.__init__이 free queue에서 0번을 꺼내 null_block으로 따로 둔다.
NULL_BLOCK_ID = 0
# 1 GiB(byte). vLLM 로그의 메모리 값은 GiB 단위다.
GIB = 1 << 30
# vLLM 0.34.0이 GPU에서 Qwen3-0.6B에 고른 block 하나의 token 수.
# 출처: logs/l02-*.metrics.txt의 vllm:cache_config_info{block_size="64"}.
GPU_BLOCK_SIZE = 64


def kv_bytes_per_token(layers: int, kv_heads: int, head_dim: int, dtype_bytes: int = 2) -> int:
    """token 하나가 KV cache에 차지하는 byte 수.

    Args:
        layers: decoder layer 수.
        kv_heads: Key·Value head 수(GQA면 Query head보다 적다).
        head_dim: head 하나의 차원.
        dtype_bytes: 원소 하나의 byte(BF16·FP16 2, FP32 4, FP8 1).

    Returns:
        2(Key와 Value) × layers × kv_heads × head_dim × dtype_bytes.

    예) GPT-2(12, 12, 64) -> 36,864, Qwen2.5-7B(28, 4, 128) -> 57,344
    """
    return 2 * layers * kv_heads * head_dim * dtype_bytes


def requests_that_fit(free_bytes: float, per_token: int, length: int) -> int:
    """남은 메모리에 길이 length인 요청의 KV가 통째로 몇 개 들어가나.

    Args:
        free_bytes: KV cache에 쓸 수 있는 byte.
        per_token: token 하나의 KV byte.
        length: 요청 하나의 token 수(prompt + 생성).

    Returns:
        floor(free_bytes / (length × per_token)).
    """
    return math.floor(free_bytes / (length * per_token))


def cdiv(a: int, b: int) -> int:
    """올림 나눗셈. token a개를 담는 데 필요한 block 수(block 하나에 b개)."""
    return -(-a // b)


@dataclass(eq=False)
class Block:
    """KV cache block 하나. 번호가 곧 GPU 메모리 안의 자리(physical block)다.

    Attributes:
        block_id: 0 이상 block 수 미만.
        ref_cnt: 이 block을 쓰는 요청 수. 0이면 free queue에 있다.
    """

    block_id: int
    ref_cnt: int = 0


class BlockPool:
    """기동 때 block을 전부 만들어 두고, 빈 block의 줄에서 앞부터 꺼내 준다.

    Args:
        num_blocks: null block을 포함한 block 수(실제: num_gpu_blocks).

    지키는 성질: 줄에 있는 block은 모두 ref_cnt가 0이고, null block은 줄에 들어가지 않는다.
    """

    def __init__(self, num_blocks: int) -> None:
        self.blocks = [Block(i) for i in range(num_blocks)]
        # 처음 줄은 번호 순서다. 그 앞의 0번을 null block으로 떼어 둔다.
        self.free_queue: deque[Block] = deque(self.blocks)
        self.null_block = self.free_queue.popleft()

    def get_new_blocks(self, n: int) -> list[Block]:
        """줄의 앞에서 block n개를 꺼낸다. 모자라면 ValueError."""
        if n > len(self.free_queue):
            # 실제: 스케줄러가 미리 빈 block 수를 보고 요청을 넣지 않거나 preemption한다.
            raise ValueError(f"free block {len(self.free_queue)}개로 {n}개를 줄 수 없다")
        taken = [self.free_queue.popleft() for _ in range(n)]
        for b in taken:
            b.ref_cnt = 1
        return taken

    def free_blocks(self, ordered: Iterable[Block]) -> None:
        """받은 순서대로 ref_cnt를 내리고, 0이 된 block을 그 순서 그대로 줄 앞에 붙인다."""
        freed = []
        for b in ordered:
            if b is self.null_block:
                continue
            b.ref_cnt -= 1
            if b.ref_cnt == 0:
                freed.append(b)
        # extendleft는 하나씩 앞에 넣어 순서가 뒤집히므로, 미리 뒤집어 받은 순서를 지킨다.
        self.free_queue.extendleft(reversed(freed))

    def free_ids(self) -> list[int]:
        """줄의 block 번호를 앞에서부터."""
        return [b.block_id for b in self.free_queue]


@dataclass
class KVCacheManager:
    """요청마다 block 목록(block table의 한 줄)을 들고, 모자란 만큼만 block을 더 붙인다.

    Attributes:
        num_blocks: null block 포함 block 수.
        block_size: block 하나의 token 수.
    """

    num_blocks: int
    block_size: int
    pool: BlockPool = field(init=False)
    tables: dict[str, list[Block]] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        self.pool = BlockPool(self.num_blocks)

    def allocate(self, rid: str, num_tokens: int) -> list[int]:
        """rid가 token num_tokens개를 담도록 block을 더 붙이고, 새로 받은 block 번호를 돌려준다."""
        blocks = self.tables.setdefault(rid, [])
        # 이미 가진 block의 빈자리를 먼저 쓴다. 넘칠 때만 새 block을 받는다.
        need = cdiv(num_tokens, self.block_size) - len(blocks)
        if need <= 0:
            return []
        new = self.pool.get_new_blocks(need)
        blocks.extend(new)
        return [b.block_id for b in new]

    def free(self, rid: str) -> None:
        """끝난 요청의 block을 돌려준다. 실제: 맨 뒤 block부터 넘겨 뒤쪽 block이 줄 맨 앞에 선다."""
        self.pool.free_blocks(reversed(self.tables.pop(rid)))

    def block_table(self, rid: str) -> list[int]:
        """rid의 block 번호 목록. i번째 값이 요청 안 i번째 block(logical)의 자리(physical)다."""
        return [b.block_id for b in self.tables[rid]]

    def slot_mapping(self, rid: str, positions: Iterable[int]) -> list[int]:
        """요청 안의 token 위치를 KV cache 전체의 slot 번호로 바꾼다.

        slot = block_table[pos // block_size] × block_size + pos % block_size.
        예) block table [8, 6, 3], block_size 4, 위치 0~9 -> [32, 33, 34, 35, 24, 25, 26, 27, 12, 13]
        """
        table = self.block_table(rid)
        return [
            table[p // self.block_size] * self.block_size + p % self.block_size for p in positions
        ]


# 글의 요청 4개: 이름 -> (도착 step, prompt token 수, 생성 token 수).
REQUESTS = {"A": (1, 6, 6), "B": (1, 3, 2), "C": (2, 6, 4), "D": (3, 4, 3)}
# step마다 (요청별로 이번에 계산할 token 수, 이 step에 끝나는 요청).
# max_num_seqs=3, max_num_batched_tokens=8인 continuous batching의 순서다(lesson 03의 scheduler가 만든다).
SCHEDULE: list[tuple[dict[str, int], list[str]]] = [
    ({"A": 6, "B": 2}, []),
    ({"A": 1, "B": 1, "C": 6}, []),
    ({"A": 1, "B": 1, "C": 1}, ["B"]),
    ({"A": 1, "C": 1, "D": 4}, []),
    ({"A": 1, "C": 1, "D": 1}, ["C"]),
    ({"A": 1, "D": 1}, ["A", "D"]),
]


@dataclass
class StepRecord:
    """step 하나의 기록. tokens는 요청별 KV에 쌓인 token 수, tables는 요청별 block table."""

    step: int
    tokens: dict[str, int]
    tables: dict[str, list[int]]
    new_blocks: dict[str, list[int]]
    finished: list[str]
    free_queue: list[int]


def replay(num_blocks: int = 12, block_size: int = 4) -> tuple[KVCacheManager, list[StepRecord]]:
    """SCHEDULE을 따라 block을 주고받고 step마다 기록을 남긴다.

    Args:
        num_blocks: null block 포함 block 수. 글은 12.
        block_size: block 하나의 token 수. 글은 4.

    Returns:
        (manager, step 기록 목록).
    """
    kv = KVCacheManager(num_blocks, block_size)
    computed: dict[str, int] = {}
    log = []
    for step, (scheduled, finished) in enumerate(SCHEDULE, start=1):
        new = {}
        # 실제: Scheduler.schedule()이 이번 step에 계산할 token이 들어갈 자리를 먼저 받는다.
        for rid, n in scheduled.items():
            computed[rid] = computed.get(rid, 0) + n
            got = kv.allocate(rid, computed[rid])
            if got:
                new[rid] = got
        tables = {rid: kv.block_table(rid) for rid in scheduled}
        tokens = {rid: computed[rid] for rid in scheduled}
        # 실제: update_from_output()에서 끝난 요청이 block을 돌려준다.
        for rid in finished:
            kv.free(rid)
        log.append(StepRecord(step, tokens, tables, new, list(finished), kv.pool.free_ids()))
    return kv, log


@dataclass(frozen=True)
class FillRow:
    """step 하나에서 KV에 실제로 찬 token(stored), 연속 방식이 잡은 자리(reserved), block 방식이 잡은 자리(held)."""

    step: int
    stored: int
    reserved: int
    held: int


def fill_ratio(log: list[StepRecord], block_size: int, max_len: int) -> list[FillRow]:
    """두 방식이 잡아 둔 자리와 실제로 찬 자리를 step마다 센다.

    Args:
        log: replay()의 기록.
        block_size: block 하나의 token 수.
        max_len: 연속 방식이 요청마다 잡아 두는 길이(가장 긴 요청의 prompt + 생성).

    Returns:
        FillRow 목록. 연속 방식은 요청마다 max_len, block 방식은 block 수 × block_size를 잡는다.
    """
    rows = []
    for rec in log:
        stored = sum(rec.tokens.values())
        reserved = max_len * len(rec.tokens)
        held = block_size * sum(len(t) for t in rec.tables.values())
        rows.append(FillRow(rec.step, stored, reserved, held))
    return rows


def kv_cache_tokens(kv_bytes: float, per_token: int, unit: int) -> int:
    """KV cache에 쓸 byte를 token 수로 바꾸고 unit의 배수로 내린다.

    Args:
        kv_bytes: warmup 뒤 남은 KV cache용 byte.
        per_token: token 하나의 KV byte(모든 layer 합).
        unit: 내림 단위(token). 실제: block 하나의 token 수. CPU판 예는 128, GPU판 Qwen3-0.6B는 64.

    Returns:
        floor(kv_bytes / per_token / unit) × unit.

    예) 0.62 GiB, 12,288 B/token, 128 -> 54,144
    """
    return math.floor(kv_bytes / per_token / unit) * unit


def blocks_to_tokens_gib(blocks: int, block_size: int, per_token: int) -> tuple[int, float]:
    """GPU 기동 로그의 block 수를 token 수와 GiB로 바꾼다.

    Args:
        blocks: 로그 "Extended KV cache to N blocks"의 N.
        block_size: block 하나의 token 수. vLLM 0.34.0이 GPU의 Qwen3-0.6B에 고른 값은 64다.
        per_token: token 하나의 KV byte(모든 layer 합).

    Returns:
        (token 수, GiB). token 수는 로그의 "GPU KV cache size"와 같다.

    예) 856 block, 64, 114,688 B/token -> (54,784, 5.85…)
    """
    # 실제: block 하나는 모든 layer의 K와 V를 block_size token만큼 담는다(Qwen3-0.6B, BF16이면 7 MiB).
    tokens = blocks * block_size
    return tokens, tokens * per_token / GIB


def max_concurrency(kv_tokens: int, max_model_len: int) -> float:
    """요청 하나가 max_model_len을 다 쓸 때 동시에 들어가는 요청 수. vLLM 로그의 Maximum concurrency."""
    return kv_tokens / max_model_len
