"""글의 radix tree 예제를 engine으로 돌리는 함수들.

요청은 앞 글들과 같다. system prompt S1~S8에 A = S + 2 token, B = S + 6 token, C는 겹치지 않는 22 token,
D = X1~X4 + S5~S8 + 2 token, E = S + 3 token이다. KV cache 자리는 30 token, page 크기는 1(SGLang 기본값)이다.
요청은 하나씩 들어와 prompt를 계산하고 출력 token 1개를 낸 뒤 끝난다. 끝난 요청의 token은 tree에 들어간다.

- `order_traces("ABCE")`: B가 [S1~A2]를 나눠 8 token을 hit하고, C를 위해 [A1 A2]와 [B1~B6]이 지워지고,
  E가 잠근 [S1~S8] 대신 [C1~C22]가 통째로 지워진다.
- `order_traces("ACB")`: C를 위해 2 token만 모자라도 [S1~A2] 10 token이 통째로 지워져 B는 hit 0이다.
- `probe_d()`: D는 root에 X1로 시작하는 자식이 없어 hit 0이다.
- `lock_demo()`: 실행 중인 B가 잠근 [S1~S8]은 지우지 못한다.
- `bound_demo()`: tree에 B가 통째로 있어도 같은 B는 13 token만 hit한다.
- `real_scale_table()` 등: Qwen3-0.6B 크기에서 page 크기마다의 hit.

짝이 되는 실제 코드: SGLang radix_cache.py, commit 9759145300115c5da65c24d0e8b9f43afbf5c413
https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/radix_cache.py

실제 SGLang은 요청을 묶어 한 번에 prefill하고, 기다리는 요청의 순서를 정책(기본 fcfs)으로 정한다.
여기서는 차례의 효과만 보려고 요청을 하나씩 끝까지 돌린다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from mini_engine.config import EngineConfig, ModelConfig
from mini_engine.engine_core import EngineCore
from mini_engine.prefix_scenarios import D_HEAD_IDS, D_QUESTION_IDS, shared_prefix_hit
from mini_engine.radix_cache import EvictEvent, SplitEvent
from mini_engine.radix_kv_cache_manager import RadixKVCacheManager
from mini_engine.request import Request
from mini_engine.scenarios import C_FIRST_ID, POOL_C_LEN, QUESTION_IDS, SYSTEM_PROMPT_IDS

# 글의 예제: KV cache에 token 30개의 KV만 들어간다.
RADIX_NUM_SLOTS = 30
# SGLang 기본 page 크기. 출처: arg_groups/overrides.py `_page_size_default`(1752줄).
RADIX_PAGE_SIZE = 1
# E = S + 3 token. 글의 요청 E.
E_QUESTION_IDS = [8001, 8002, 8003]
# 잠금 예제에서 지우려는 token 수. 글의 시뮬레이션 출력 "5 token을 지우려 했지만".
LOCK_EVICT_TOKENS = 5
# 실제 규모 예제의 질문 길이(token). ei 글 시리즈 공통 값.
REAL_QUESTION_LEN = 20
# 공통 prefix 길이. 출처: PagedAttention 논문 Figure 16의 번역 실험 값(80, 341 token).
REAL_PREFIXES = (80, 341)
# 견줄 page 크기. 1은 SGLang 기본, 64는 vLLM 기본 block 크기(config/cache.py 188줄).
REAL_PAGE_SIZES = (1, 4, 16, 64)
RESEND_PAGE_SIZES = (1, 16, 64)
# 같은 prompt를 다시 보내는 예제의 길이. 1024는 64의 배수, 1025는 하나 더 긴 값이다.
RESEND_LENS = (1024, 1025)
# 공통 prefix 길이 바꾸기 예제의 값. 64의 배수 앞뒤와 글의 341을 넣었다.
PREFIX_SWEEP = (60, 64, 65, 100, 127, 128, 200, 341, 500)

# token id 구간 → 글에서 부르는 이름. (첫 id, 글자). S1~S8, A1, B1, C1, X1, D1, E1.
_NAME_RANGES = (
    (SYSTEM_PROMPT_IDS[0], "S"),
    (QUESTION_IDS["A"][0], "A"),
    (QUESTION_IDS["B"][0], "B"),
    (C_FIRST_ID, "C"),
    (D_HEAD_IDS[0], "X"),
    (D_QUESTION_IDS[0], "D"),
    (E_QUESTION_IDS[0], "E"),
)
# 한 이름 구간의 최대 길이. 구간의 첫 id끼리 1000씩 떨어져 있다.
_NAME_RANGE_LEN = 1000


def radix_prompts() -> dict[str, list[int]]:
    """글의 요청 A, B, C, D, E의 token id. 길이는 10, 14, 22, 10, 11."""
    s = list(SYSTEM_PROMPT_IDS)
    return {
        "A": s + QUESTION_IDS["A"],
        "B": s + QUESTION_IDS["B"],
        "C": list(range(C_FIRST_ID, C_FIRST_ID + POOL_C_LEN)),
        # D의 5~8번째 token은 S5~S8이다. tree에 같은 token이 있지만 root에서 내려갈 길이 없다.
        "D": D_HEAD_IDS + s[4:] + D_QUESTION_IDS,
        "E": s + E_QUESTION_IDS,
    }


def token_name(token_id: int) -> str:
    """token id를 글의 이름으로 바꾼다. 예: 1001 → "S1", 3006 → "B6". 모르는 id는 숫자 그대로."""
    for first, letter in _NAME_RANGES:
        if first <= token_id < first + _NAME_RANGE_LEN:
            return f"{letter}{token_id - first + 1}"
    return str(token_id)


def span(tokens: list[int]) -> str:
    """token 목록을 글의 표기로 줄인다. 3개 이하면 모두, 넘으면 처음~끝.

    예:
        >>> span([2001, 2002]), span(list(range(1001, 1009)))
        ('A1 A2', 'S1~S8')
    """
    names = [token_name(t) for t in tokens]
    return " ".join(names) if len(names) <= 3 else f"{names[0]}~{names[-1]}"


def make_radix_core(
    num_slots: int = RADIX_NUM_SLOTS, page_size: int = RADIX_PAGE_SIZE
) -> EngineCore:
    """radix tree를 쓰는 engine. KV 자리 num_slots개(page num_slots // page_size개 + 0번 page)."""
    cfg = EngineConfig(
        block_size=page_size,
        num_gpu_blocks=num_slots // page_size + 1,  # 0번 page는 비워 둔다
        prefix_cache="radix",
    )
    return EngineCore(cfg)


def radix_manager(core: EngineCore) -> RadixKVCacheManager:
    """engine의 radix manager를 꺼낸다."""
    kv = core.scheduler.kv_cache_manager
    assert isinstance(kv, RadixKVCacheManager)
    return kv


@dataclass
class ServeTrace:
    """요청 하나가 들어와 끝날 때까지의 기록.

    Attributes:
        name: 요청 이름.
        num_tokens: prompt token 수.
        bound: 찾는 길이의 상한(token 수 - 1).
        hit: tree에서 찾은 token 수.
        free_before: 들어오기 전 빈 자리 수(token).
        evicted: 자리를 만들려고 지운 leaf. 지운 차례대로.
        splits: 찾기 도중 일어난 node 나누기.
        free_after: 끝나고 tree에 넣은 뒤 빈 자리 수.
        tree_size: 끝난 뒤 tree에 든 token 수.
        tree_lines: 끝난 뒤의 tree 그림.
    """

    name: str
    num_tokens: int
    bound: int
    hit: int
    free_before: int
    evicted: list[EvictEvent] = field(default_factory=list)
    splits: list[SplitEvent] = field(default_factory=list)
    free_after: int = 0
    tree_size: int = 0
    tree_lines: list[str] = field(default_factory=list)

    @property
    def computed(self) -> int:
        """새로 계산한 token 수."""
        return self.num_tokens - self.hit

    @property
    def short(self) -> int:
        """빈 자리보다 모자란 token 수. 이만큼 이상을 tree에서 지운다."""
        return max(0, self.computed - self.free_before)

    @property
    def num_evicted(self) -> int:
        """지운 token 수."""
        return sum(len(e.key) for e in self.evicted)

    def lines(self) -> list[str]:
        """글의 시뮬레이션 출력과 같은 모양의 줄."""
        out = [f"{self.name} 도착: token {self.num_tokens}개, 찾는 길이의 상한 {self.bound}"]
        out += [
            f"    나눔: [{span(s.before)}] -> [{span(s.head)}] 아래 [{span(s.tail)}]"
            for s in self.splits
        ]
        out.append(
            f"  hit {self.hit} token, 새로 계산 {self.computed} token, 빈자리 {self.free_before}"
        )
        if self.evicted:
            out.append(f"  자리 {self.short}개가 모자라 지운다")
            out += [_evict_line(e) for e in self.evicted]
            out.append(
                f"  지운 token {self.num_evicted}개, 빈자리 {self.free_before + self.num_evicted}"
            )
        out.append(
            f"  {self.name} 끝, tree에 든 token {self.tree_size}개, 빈자리 {self.free_after}"
        )
        return out + ["    " + line for line in self.tree_lines]


def _evict_line(e: EvictEvent) -> str:
    """지운 leaf 한 줄."""
    return (
        f"    지움: leaf [{span(e.key)}] {len(e.key)} token (마지막 사용 시각 {e.last_access_time})"
    )


def serve(core: EngineCore, name: str, ids: list[int]) -> ServeTrace:
    """요청 하나를 넣어 끝날 때까지 돌리고 기록을 돌려준다. 출력 token 1개라 step 하나에 끝난다."""
    kv = radix_manager(core)
    tree = kv.tree
    num_splits, num_evicts = len(tree.split_log), len(tree.evict_log)
    trace = ServeTrace(name, len(ids), len(ids) - 1, 0, kv.allocator.available_size())
    core.add_request(Request(name, ids, max_tokens=1))
    records = core.run_until_done()
    trace.hit = records[0].prefix_hits[name]
    trace.splits = tree.split_log[num_splits:]
    trace.evicted = tree.evict_log[num_evicts:]
    trace.free_after = kv.allocator.available_size()
    trace.tree_size = tree.total_size()
    trace.tree_lines = tree.lines(span)
    return trace


def order_traces(order: str = "ABCE") -> list[ServeTrace]:
    """새 engine에 요청을 order 차례로 하나씩 보내고 요청마다의 기록을 돌려준다.

    예: order_traces("ACB")[2].hit == 0. B가 C 뒤에 오면 A의 가지가 통째로 지워져 있다.
    """
    core = make_radix_core()
    prompts = radix_prompts()
    return [serve(core, name, prompts[name]) for name in order]


@dataclass
class ProbeTrace:
    """넣지 않고 찾기만 한 결과."""

    first_token: str  # 찾는 요청의 첫 token 이름
    root_children: list[str]  # root 자식들의 첫 token 이름
    hit: int


def probe_d() -> ProbeTrace:
    """A, B가 끝난 tree에서 D를 찾기만 한다. root에 X1로 시작하는 자식이 없어 hit 0."""
    core = make_radix_core()
    prompts = radix_prompts()
    for name in "AB":
        serve(core, name, prompts[name])
    tree = radix_manager(core).tree
    d = prompts["D"]
    match = tree.match_prefix(d[: len(d) - 1])
    children = [token_name(c.key[0]) for c in tree.root.children.values()]
    return ProbeTrace(token_name(d[0]), children, match.prefix_len)


@dataclass
class LockDemo:
    """실행 중인 요청이 잠근 node를 지우지 못하는 예제의 결과."""

    hit: int  # B의 hit
    locked: str  # B가 잠근 node의 표기
    lock_ref: int  # 그 node의 lock_ref
    evictable: list[str]  # 지우기 직전 지울 수 있는 leaf의 표기
    requested: int  # 지우려 한 token 수
    evicted: list[EvictEvent]  # 실제로 지운 leaf
    tree_lines: list[str]  # 지운 뒤의 tree(lock_ref 포함)


def lock_demo(requested: int = LOCK_EVICT_TOKENS) -> LockDemo:
    """A가 끝난 tree에 B를 넣어 prefill만 하고(실행 중), 그 상태에서 requested token을 지워 본다."""
    core = make_radix_core()
    prompts = radix_prompts()
    serve(core, "A", prompts["A"])
    kv = radix_manager(core)
    # 출력 2 token이라 첫 step 뒤에도 B는 running이다. 찾은 [S1~S8]을 잠그고 있다.
    core.add_request(Request("B", prompts["B"], max_tokens=2))
    core.step()
    record = core.history[-1]
    node = kv.locked_node("B")
    assert node is not None
    evictable = [span(n.key) for n in kv.tree.evictable_leaves()]
    before = len(kv.tree.evict_log)
    kv.tree.evict(requested)
    return LockDemo(
        hit=record.prefix_hits["B"],
        locked=span(node.key),
        lock_ref=node.lock_ref,
        evictable=evictable,
        requested=requested,
        evicted=kv.tree.evict_log[before:],
        tree_lines=kv.tree.lines(span, show_lock=True),
    )


def bound_demo() -> ServeTrace:
    """A, B가 끝난 tree에 같은 B를 다시 보낸다. 상한 13이라 [B1~B6]을 [B1~B5]와 [B6]으로 나누고 13 hit."""
    core = make_radix_core()
    prompts = radix_prompts()
    for name in "AB":
        serve(core, name, prompts[name])
    return serve(core, "B 다시", prompts["B"])


def radix_shared_prefix_hit(prefix_len: int, question_len: int, page_size: int) -> int:
    """같은 prefix 뒤에 서로 다른 질문이 붙은 두 요청에서 둘째가 tree에서 찾는 token 수.

    첫 요청을 계산하고 끝내 tree에 넣은 뒤 둘째 요청의 hit을 RadixKVCacheManager로 센다.
    question_len이 0이면 같은 prompt를 그대로 다시 보낸 경우다.

    예: prefix 341, 질문 20 → page 1이면 341, page 16이면 336, page 64이면 320.
    """
    prefix = list(range(10_000, 10_000 + prefix_len))
    first = Request("first", prefix + list(range(20_000, 20_000 + question_len)), 1)
    second = Request("second", prefix + list(range(30_000, 30_000 + question_len)), 1)
    if question_len == 0:
        second = Request("second", list(prefix), 1)
    # 두 요청이 모두 들어가고도 남을 page 수(0번 page 포함).
    manager = RadixKVCacheManager(2 * (first.num_tokens // page_size + 2), page_size)
    manager.allocate_slots(first, first.num_tokens)
    # prompt 전체의 KV를 적었다고 두고 끝낸다. free가 계산을 마친 꽉 찬 page를 tree에 넣는다.
    first.num_computed_tokens = first.num_tokens
    manager.free(first)
    _, hit = manager.get_computed_blocks(second)
    return hit


@dataclass
class RealScaleRow:
    """실제 규모 표의 한 줄."""

    prefix: int  # 공통 prefix 길이(token)
    page_size: int
    bound: int  # 찾는 길이의 상한
    hit: int
    recompute_mib: float  # prefix 가운데 다시 계산하는 token의 KV 크기(MiB)

    @property
    def recompute(self) -> int:
        """prefix 가운데 다시 계산하는 token 수."""
        return self.prefix - self.hit


def real_scale_table(
    prefixes: tuple[int, ...] = REAL_PREFIXES,
    page_sizes: tuple[int, ...] = REAL_PAGE_SIZES,
    question_len: int = REAL_QUESTION_LEN,
    model: ModelConfig | None = None,
) -> list[RealScaleRow]:
    """공통 prefix 뒤에 질문이 붙은 요청의 page 크기마다 hit. Qwen3-0.6B면 token 하나의 KV는 112 KiB."""
    model = model or ModelConfig()
    rows = []
    for prefix in prefixes:
        for size in page_sizes:
            hit = radix_shared_prefix_hit(prefix, question_len, size)
            mib = model.kv_bytes(prefix - hit) / 2**20
            rows.append(RealScaleRow(prefix, size, prefix + question_len - 1, hit, mib))
    return rows


def resend_table(
    lens: tuple[int, ...] = RESEND_LENS, page_sizes: tuple[int, ...] = RESEND_PAGE_SIZES
) -> list[tuple[int, int, int]]:
    """같은 prompt를 그대로 다시 보낸 요청의 (prompt 길이, page 크기, hit)."""
    return [(n, p, radix_shared_prefix_hit(n, 0, p)) for n in lens for p in page_sizes]


def prefix_sweep(
    prefixes: tuple[int, ...] = PREFIX_SWEEP, question_len: int = REAL_QUESTION_LEN
) -> list[tuple[int, int, int]]:
    """(공통 prefix 길이, page 1 hit, page 64 hit). page 64는 64의 배수로 내려 맞춘다."""
    return [
        (
            p,
            radix_shared_prefix_hit(p, question_len, 1),
            radix_shared_prefix_hit(p, question_len, 64),
        )
        for p in prefixes
    ]


def vllm_vs_sglang(prefix_len: int = 341, question_len: int = REAL_QUESTION_LEN) -> dict[str, int]:
    """같은 요청 둘에서 vLLM(block hash, block 64)과 SGLang(radix tree, page 1)의 hit."""
    return {
        "vLLM block hash, block 64": shared_prefix_hit(prefix_len, question_len, 64),
        "SGLang radix tree, page 1": radix_shared_prefix_hit(prefix_len, question_len, 1),
    }
