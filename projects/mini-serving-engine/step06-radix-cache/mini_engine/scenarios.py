"""글의 예제를 이 패키지로 돌리는 함수들. 테스트, 노트북, `python -m mini_engine`이 함께 쓴다.

짝이 되는 실제 코드: 없음. 실제 vLLM에서 같은 값을 보려면 scheduler에 로그를 넣어야 한다.
"""

from __future__ import annotations

from dataclasses import dataclass

from mini_engine.api_server import ToyTokenizer
from mini_engine.config import DEFAULT_NUM_GPU_BLOCKS, EngineConfig, ModelConfig
from mini_engine.engine_core import EngineCore, StepRecord
from mini_engine.request import Request, RequestStatus

# 글의 예제 문장과 그 token id. ToyTokenizer().encode(EXAMPLE_PROMPT)와 같다.
EXAMPLE_PROMPT = "The capital of France is"
EXAMPLE_PROMPT_IDS = ToyTokenizer().encode(EXAMPLE_PROMPT)


def make_prompt_ids(prompt_len: int) -> list[int]:
    """길이 prompt_len짜리 prompt token id를 만든다.

    5 token이면 글의 예제 문장 그대로, 그 밖의 길이면 예제 문장을 되풀이해 채운다.
    scheduler는 token id의 값이 아니라 개수만 보므로 내용은 무엇이든 된다.

    예:
        >>> make_prompt_ids(7)
        [785, 6722, 315, 9625, 374, 785, 6722]
    """
    if prompt_len < 1:
        raise ValueError("prompt_len은 1 이상이어야 한다")
    reps = prompt_len // len(EXAMPLE_PROMPT_IDS) + 1
    return (EXAMPLE_PROMPT_IDS * reps)[:prompt_len]


# 요청마다 겹치지 않는 token id를 만들 때 한 요청에 비워 두는 id 폭. 가장 긴 예제 prompt(22)보다 넉넉하다.
DISTINCT_ID_STRIDE = 1000


def distinct_prompt_ids(slot: int, prompt_len: int) -> list[int]:
    """요청마다 다른 prompt token id. slot이 다르면 token이 하나도 겹치지 않는다.

    prefix caching이 켜지면 token id가 같은 block을 다시 쓴다. 글의 예제는 요청끼리 겹치는 token이 없다고
    두므로, 겹치지 않게 slot마다 id 구간을 따로 준다.

    Args:
        slot: 요청 번호. 0 이상, 150 미만(어휘 크기 151936 안에 들게).
        prompt_len: token 수. 1 이상, DISTINCT_ID_STRIDE 이하.

    예:
        >>> distinct_prompt_ids(0, 3), distinct_prompt_ids(1, 2)
        ([1000, 1001, 1002], [2000, 2001])
    """
    base = DISTINCT_ID_STRIDE * (slot + 1)
    return list(range(base, base + prompt_len))


def trace_single_request(
    prompt_len: int = 5, max_tokens: int = 3, budget: int = 2048, seed: int = 0
) -> list[StepRecord]:
    """요청 하나를 넣고 끝날 때까지 돌려 step마다의 기록을 돌려준다.

    Args:
        prompt_len: prompt token 수. 1 이상.
        max_tokens: 출력 token 수. 1 이상.
        budget: 한 step의 token budget(max_num_batched_tokens). 1 이상.
        seed: 가짜 모델 seed.

    Returns:
        step마다 StepRecord 하나.

    예:
        >>> [r.num_scheduled_tokens["req-0"] for r in trace_single_request(5000, 3, 2048)]
        [2048, 2048, 904, 1, 1]
    """
    core = EngineCore(EngineConfig(max_num_batched_tokens=budget, seed=seed))
    core.add_request(Request("req-0", make_prompt_ids(prompt_len), max_tokens))
    return core.run_until_done()


def scheduled_counts(records: list[StepRecord], req_id: str = "req-0") -> list[int]:
    """step마다 그 요청이 계산한 token 수의 목록."""
    return [r.num_scheduled_tokens.get(req_id, 0) for r in records]


def first_token_step(records: list[StepRecord], req_id: str = "req-0") -> int:
    """그 요청의 첫 출력 token이 나온 step 번호(1부터). 아직 안 나왔으면 0."""
    for r in records:
        # 처음으로 new_token_ids가 비지 않은 step이 첫 token이 나온 step이다.
        if r.new_token_ids.get(req_id):
            return r.step
    return 0


# ── 글의 예제: budget 8에 요청 넷 ─────────────────────────────────────────────
# A, B는 prompt 4 token을 계산하고 첫 출력 token을 낸 요청이다. C(prompt 10), D(prompt 3)는 이 순서로 막 도착했다.
EXAMPLE_BUDGET = 8
DECODING_PROMPT_LEN = 4
WAITING_PROMPT_LENS = {"C": 10, "D": 3}
# 예제를 몇 step 돌려도 A~D가 끝나지 않을 만큼 넉넉한 출력 수. 글의 표는 12 step까지 본다.
LONG_MAX_TOKENS = 64
# 선점 예제의 block 크기(token 수). 글이 예제를 작게 보이려고 고른 값이다. vLLM 기본은 64.
EXAMPLE_BLOCK_SIZE = 4
# 선점 예제의 KV cache block 수. token 40개 자리다. step 4가 끝나면 32개가 차고 8개가 빈다.
EXAMPLE_NUM_BLOCKS = 10
# 선점 예제에서 A의 출력 token 수. 출력 6개를 내는 step 5가 끝날 때 A가 끝나 block 3개를 돌려준다.
EXAMPLE_A_MAX_TOKENS = 6


def warm_up_decoding(
    core: EngineCore,
    names: list[str],
    prompt_len: int,
    max_tokens: dict[str, int] | None = None,
) -> None:
    """이름마다 prompt_len token짜리 요청을 넣고, 모두가 첫 token을 낼 때까지 따로 돌린다.

    이 준비 step은 기록에서 지우고 budget도 원래 값으로 돌려놓는다. 그래서 다음에 돌리는 step이
    글의 "step 1"이 된다.

    Args:
        core: 요청을 넣을 engine core.
        names: 요청 이름 목록. 이 순서대로 running 목록에 들어간다.
        prompt_len: 요청마다의 prompt token 수. 1 이상.
        max_tokens: 요청 이름 → 출력 token 수. 없는 이름은 LONG_MAX_TOKENS(64).
    """
    max_tokens = max_tokens or {}
    budget = core.scheduler.max_num_batched_tokens
    # 준비 step 하나에 모든 prompt가 들어가게 budget을 잠시 늘린다.
    core.scheduler.max_num_batched_tokens = max(budget, prompt_len * len(names))
    for slot, name in enumerate(names):
        n_out = max_tokens.get(name, LONG_MAX_TOKENS)
        # 요청끼리 token이 겹치지 않게 한다. 겹치면 prefix cache hit이 생겨 글의 예제와 달라진다.
        core.add_request(Request(name, distinct_prompt_ids(slot, prompt_len), n_out))
    core.step()
    core.scheduler.max_num_batched_tokens = budget
    core.history.clear()


def make_example_core(
    budget: int = EXAMPLE_BUDGET,
    enable_chunked_prefill: bool = True,
    threshold: int = 0,
    num_gpu_blocks: int = DEFAULT_NUM_GPU_BLOCKS,
    a_max_tokens: int = LONG_MAX_TOKENS,
    enable_prefix_caching: bool = True,
) -> EngineCore:
    """글의 예제 상태(running A, B는 decode 중, waiting C, D)를 만든 engine core를 돌려준다.

    block 하나에 token 4개(EXAMPLE_BLOCK_SIZE)를 쓴다. block 수를 따로 주지 않으면 넉넉해 선점이 없다.
    A~D의 prompt는 token이 서로 겹치지 않는다(distinct_prompt_ids).

    Args:
        budget: token budget. 1 이상. 글의 기본 예제는 8.
        enable_chunked_prefill: chunked prefill을 켤지.
        threshold: long_prefill_token_threshold. 0이면 끔.
        num_gpu_blocks: 요청에게 나눠 줄 수 있는 block 수. 선점 예제는 10. 글의 예제는 null block 없이
            세므로, engine에는 null block 하나를 더한 수를 준다.
        a_max_tokens: A의 출력 token 수. 선점 예제는 6.
        enable_prefix_caching: prefix caching을 켤지. 끄면 앞 단계와 같다.

    예:
        >>> core = make_example_core()
        >>> core.step(); core.history[0].num_scheduled_tokens
        {'A': 1, 'B': 1, 'C': 6}
    """
    cfg = EngineConfig(
        max_num_batched_tokens=budget,
        enable_chunked_prefill=enable_chunked_prefill,
        long_prefill_token_threshold=threshold,
        block_size=EXAMPLE_BLOCK_SIZE,
        # 0번 null block을 더한다. 그래서 글의 block 0~9가 여기서는 block 1~10이다.
        num_gpu_blocks=num_gpu_blocks + 1,
        enable_prefix_caching=enable_prefix_caching,
    )
    core = EngineCore(cfg)
    warm_up_decoding(core, ["A", "B"], DECODING_PROMPT_LEN, {"A": a_max_tokens})
    # A, B가 slot 0, 1을 썼으므로 C, D는 2, 3부터.
    for slot, (name, n) in enumerate(WAITING_PROMPT_LENS.items(), start=2):
        core.add_request(Request(name, distinct_prompt_ids(slot, n), LONG_MAX_TOKENS))
    return core


def run_steps(core: EngineCore, num_steps: int) -> list[StepRecord]:
    """step을 num_steps번 돌리고(그 전에 모두 끝나면 멈춘다) 이번에 돈 step의 기록을 돌려준다."""
    start = len(core.history)
    for _ in range(num_steps):
        if not core.has_unfinished_requests():
            break
        core.step()
    return core.history[start:]


def kv_tokens_after(record: StepRecord) -> int:
    """그 step이 끝난 뒤 KV cache에 든 token 수(이번 step에 들어간 요청들의 합).

    이번 step으로 끝난 요청은 block을 돌려줬으므로 뺀다. 예: block 10개 예제의 step 5 → B 9 + C 13 = 22.
    """
    return sum(n for req_id, n in record.kv_len.items() if req_id not in record.finished)


# ── 실제 규모: 16,384 token prompt 하나와 decode 중인 요청 k개 ─────────────────
LONG_PROMPT_LEN = 16384


def long_prompt_chunks(budget: int, num_decoding: int) -> list[int]:
    """decode 중인 요청 num_decoding개 곁에서 16,384 token prompt가 step마다 받는 수.

    decode 중인 요청은 prompt 1 token으로 미리 첫 token을 내 둔다. 그 뒤 긴 prompt를 넣고 첫 token이
    나올 때까지 돌린다. 모델 계산은 건너뛴다(run_model=False). scheduler가 보는 것은 token 수뿐이다.

    Args:
        budget: token budget. 2048이나 8192 같은 값.
        num_decoding: 함께 도는 decode 요청 수. 0 이상, max_num_seqs - 1 이하.

    Returns:
        step마다 긴 prompt가 받은 token 수. 길이가 곧 prefill에 걸린 step 수다.

    예:
        >>> long_prompt_chunks(2048, 100)[-1]
        800
    """
    core = EngineCore(EngineConfig(max_num_batched_tokens=budget, run_model=False))
    warm_up_decoding(core, [f"dec-{i}" for i in range(num_decoding)], 1)
    core.add_request(Request("long", make_prompt_ids(LONG_PROMPT_LEN), 1))
    records = core.run_until_done() if num_decoding == 0 else _run_until_first(core, "long")
    return [r.num_scheduled_tokens["long"] for r in records if "long" in r.num_scheduled_tokens]


def _run_until_first(core: EngineCore, req_id: str) -> list[StepRecord]:
    """req_id의 첫 token이 나올 때까지 step을 돌린다."""
    start = len(core.history)
    while not core.history[start:] or not core.history[-1].new_token_ids.get(req_id):
        core.step()
    return core.history[start:]


# ── 선점 예제: block 10개(token 40개 자리)에 요청 넷 ─────────────────────────────


def make_preempt_example_core(
    num_gpu_blocks: int = EXAMPLE_NUM_BLOCKS, enable_prefix_caching: bool = True
) -> EngineCore:
    """글의 선점 예제를 만든 engine core. budget 8, block 하나에 token 4개, A는 출력 6개에서 끝난다.

    num_gpu_blocks는 null block을 뺀 수다(앞 단계의 글과 같은 셈).

    예:
        >>> core = make_preempt_example_core()
        >>> [r.preemptions for r in run_steps(core, 5)][-1]
        [('C', 'D')]
    """
    return make_example_core(
        num_gpu_blocks=num_gpu_blocks,
        a_max_tokens=EXAMPLE_A_MAX_TOKENS,
        enable_prefix_caching=enable_prefix_caching,
    )


def block_map(record: StepRecord, num_blocks: int) -> str:
    """step이 끝난 뒤 block 1~num_blocks마다 주인의 이름 첫 글자를 적은 지도. 빈 block은 ".".

    null block(0번)은 그리지 않는다. 그래서 글의 지도(block 0부터)와 글자 하나하나가 맞는다.

    예: 나눠 줄 block 10개, step 5 뒤 → ".B.BCCCC.B"
    """
    cells = ["."] * num_blocks
    # 여러 요청이 함께 쓰는 block은 뒤에 적은 요청의 글자가 남는다. 선점 예제에는 그런 block이 없다.
    for req_id, blocks in record.block_table.items():
        for b in blocks:
            cells[b - 1] = req_id[0]
    return "".join(cells)


def output_steps(records: list[StepRecord], req_id: str, num_prior: int = 0) -> dict[int, int]:
    """그 요청의 k번째 출력 token이 나온 step 번호. {k: step}. k는 num_prior + 1부터 센다.

    Args:
        records: step 기록.
        req_id: 요청 이름.
        num_prior: records 앞에서 이미 낸 출력 수. 예제의 C, D는 0이다.

    예: block 10개 예제의 D → {1: 3, 2: 4, 3: 6}
    """
    steps: dict[int, int] = {}
    k = num_prior
    for r in records:
        # 선점 뒤 다시 계산하는 step에도 마지막에 token 하나가 나온다. 나온 만큼 센다.
        for _ in r.new_token_ids.get(req_id, []):
            k += 1
            steps[k] = r.step
    return steps


def split_text(record: StepRecord) -> str:
    """글의 표처럼 "A1 B1 C1" 꼴로 나눔을 적는다."""
    return " ".join(f"{r}{n}" for r, n in record.num_scheduled_tokens.items())


# ── 실제 규모: Qwen3-0.6B에서 prompt 16,384 + 출력 1,000 token인 요청을 선점하면 ─────
RECOMPUTE_OUTPUT_LEN = 1000


def discarded_kv_bytes(num_tokens: int, model: ModelConfig | None = None) -> int:
    """선점으로 버린 KV cache의 byte 수. 예: 17,383 token → 1,993,621,504 byte(1.86 GiB)."""
    return (model or ModelConfig()).kv_bytes(num_tokens)


def recompute_chunks(
    budget: int,
    num_decoding: int,
    prompt_len: int = LONG_PROMPT_LEN,
    num_output: int = RECOMPUTE_OUTPUT_LEN,
) -> list[int]:
    """출력 num_output개를 낸 뒤 선점된 요청이 다시 들어와 step마다 계산하는 token 수.

    선점 순간의 상태를 바로 만든다: 출력 token num_output개를 들고, 계산을 마친 token 수는 0,
    waiting 맨 앞. 돌려준 block을 다른 요청이 모두 가져갔다고 본다. 그래서 prefix cache hit이 없다.
    다시 계산할 token은 prompt_len + num_output개다. decode 요청 num_decoding개가 곁에서 돈다.

    Args:
        budget: token budget.
        num_decoding: 함께 도는 decode 요청 수. 0 이상.
        prompt_len: prompt token 수.
        num_output: 선점 전에 낸 출력 token 수.

    Returns:
        step마다 그 요청이 받은 token 수. 길이가 곧 재계산에 걸린 step 수다.

    예:
        >>> recompute_chunks(2048, 100)
        [1948, 1948, 1948, 1948, 1948, 1948, 1948, 1948, 1800]
    """
    core = EngineCore(EngineConfig(max_num_batched_tokens=budget, run_model=False))
    warm_up_decoding(core, [f"dec-{i}" for i in range(num_decoding)], 1)
    req = Request("long", make_prompt_ids(prompt_len), num_output + 1)
    # 선점된 뒤의 모습: 출력은 그대로 들고, 계산한 token은 0이다.
    req.output_token_ids = [0] * num_output
    req.status = RequestStatus.PREEMPTED
    req.num_preemptions = 1
    # 선점 직전에 KV cache에 있던 token 수. 마지막 출력 token은 아직 계산하기 전이었다.
    req.max_num_computed_tokens = prompt_len + num_output - 1
    core.add_request(req)
    records = _run_until_first(core, "long")
    return [r.num_scheduled_tokens["long"] for r in records if "long" in r.num_scheduled_tokens]


# ── block pool 예제: block 8개(0번은 null block), 요청 A, C, B가 차례로 ─────────────
# 글이 고른 작은 값이다. block 8개 가운데 0번은 null block이라 요청에게 줄 수 있는 것은 1~7번이다.
POOL_NUM_BLOCKS = 8
# 글의 예제 block 크기(token 수). 실제 기본 64를 줄인 값이다(config/cache.py L188).
POOL_BLOCK_SIZE = 4
# A와 B가 함께 쓰는 system prompt S1~S8의 token id. block 2개를 꽉 채운다.
# 글이 예로 든 번호다(S1~S8 = 1001~1008). 이 번호여야 block hash가 글의 표(baa3d12f, c7f36bf7)와 같다.
SYSTEM_PROMPT_IDS = list(range(1001, 1009))
SYSTEM_PROMPT_LEN = len(SYSTEM_PROMPT_IDS)
# system prompt 뒤에 붙는 질문의 token id. A = S1~S8 + 2 token, B = S1~S8 + 6 token(글이 예로 든 번호).
QUESTION_IDS = {"A": [2001, 2002], "B": list(range(3001, 3007))}
POOL_QUESTION_LENS = {name: len(ids) for name, ids in QUESTION_IDS.items()}
# C는 누구와도 겹치지 않는 22 token. 첫 id는 다른 예제의 번호와 겹치지 않게 골랐다.
POOL_C_LEN = 22
C_FIRST_ID = 6001
# 글이 요청을 넣는 순서. C가 A와 B 사이에 와서 A가 남긴 block을 가져간다.
POOL_ORDER = ("A", "C", "B")
# 한 step에 prompt 하나를 다 계산할 만큼 넉넉한 budget. 이 예제는 budget을 보지 않는다.
POOL_BUDGET = 2048


@dataclass
class PoolEvent:
    """block pool 예제의 한 줄. 글의 표 "때 / 꺼낸 block / 내보낸 block / 빈 block 줄"과 같다.

    Attributes:
        when: "처음", "A 도착", "A 끝" 꼴.
        taken: 빈 block 줄 앞에서 꺼낸 block id. 꺼낸 순서대로. hit한 block은 넣지 않는다.
        evicted: 꺼내면서 hash를 지운 block id.
        queue: 이 일이 끝난 뒤 빈 block 줄. 앞(먼저 나갈 쪽)부터.
        hit_tokens: 도착한 요청이 prefix cache에서 찾은 token 수. block 크기의 배수.
        block_table: 도착한 요청이 받은 block id 전부. hit한 block이 앞에 온다.
    """

    when: str
    taken: list[int]
    evicted: list[int]
    queue: list[int]
    hit_tokens: int = 0
    block_table: list[int] | None = None


def pool_example_prompts(c_len: int = POOL_C_LEN) -> dict[str, list[int]]:
    """글의 예제 prompt. A와 B는 앞 8 token(system prompt)이 같고, C는 누구와도 겹치지 않는다.

    예:
        >>> {k: len(v) for k, v in pool_example_prompts().items()}
        {'A': 10, 'B': 14, 'C': 22}
    """
    prompts = {name: SYSTEM_PROMPT_IDS + ids for name, ids in QUESTION_IDS.items()}
    prompts["C"] = list(range(C_FIRST_ID, C_FIRST_ID + c_len))
    return prompts


def make_pool_example_core(
    num_gpu_blocks: int = POOL_NUM_BLOCKS,
    free_tail_first: bool = True,
    enable_prefix_caching: bool = True,
) -> EngineCore:
    """block pool 예제용 engine core. num_gpu_blocks는 null block을 넣은 수다(글과 같은 셈)."""
    cfg = EngineConfig(
        max_num_batched_tokens=POOL_BUDGET,
        num_gpu_blocks=num_gpu_blocks,
        block_size=POOL_BLOCK_SIZE,
        enable_prefix_caching=enable_prefix_caching,
    )
    core = EngineCore(cfg)
    # 실제 vLLM은 늘 끝 block부터 돌려준다. 앞 block부터 돌려주면 어떻게 되는지 보려고 연 손잡이다.
    core.scheduler.kv_cache_manager.free_tail_first = free_tail_first
    return core


def run_pool_example(
    order: tuple[str, ...] = POOL_ORDER,
    num_gpu_blocks: int = POOL_NUM_BLOCKS,
    c_len: int = POOL_C_LEN,
    free_tail_first: bool = True,
) -> list[PoolEvent]:
    """요청을 order 순서로 하나씩 넣고, 요청마다 도착(block을 꺼냄)과 끝(block을 돌려줌)을 적는다.

    요청은 모두 출력 token 1개를 내고 끝난다. 그래서 요청 하나가 step 하나에 들어와서 끝난다.
    다음 요청은 앞 요청이 끝난 뒤에 넣는다.

    Args:
        order: 요청을 넣는 순서. "A", "B", "C" 가운데에서.
        num_gpu_blocks: null block을 넣은 block 수. 글의 기본은 8.
        c_len: C의 prompt 길이.
        free_tail_first: 끝 block부터 돌려줄지. 실제 vLLM은 True.

    Returns:
        "처음" 한 줄과 요청마다 "X 도착", "X 끝" 두 줄.

    예:
        >>> [e.queue for e in run_pool_example(("A",))]
        [[1, 2, 3, 4, 5, 6, 7], [4, 5, 6, 7], [3, 4, 5, 6, 7, 2, 1]]
    """
    core = make_pool_example_core(num_gpu_blocks, free_tail_first)
    prompts = pool_example_prompts(c_len)
    pool = core.scheduler.kv_cache_manager.block_pool
    events = [PoolEvent("처음", [], [], pool.free_block_queue.block_ids())]
    for name in order:
        core.add_request(Request(name, prompts[name], 1))
        core.step()
        r = core.history[-1]
        hit = r.prefix_hits[name]
        table = r.new_block_ids[name]
        # hit한 block은 줄에서 빼내기는 해도(touch) 앞에서 꺼낸 것이 아니므로 따로 센다.
        taken = table[hit // POOL_BLOCK_SIZE :]
        events.append(
            PoolEvent(f"{name} 도착", taken, r.evicted, r.free_queue_scheduled, hit, table)
        )
        events.append(PoolEvent(f"{name} 끝", [], [], r.free_queue))
    return events


def pool_event(events: list[PoolEvent], when: str) -> PoolEvent:
    """events에서 when 줄을 찾는다. 예: pool_event(events, "B 도착").hit_tokens == 4."""
    (event,) = [e for e in events if e.when == when]
    return event


def b_hit_tokens(num_gpu_blocks: int = POOL_NUM_BLOCKS, c_len: int = POOL_C_LEN) -> int:
    """A, C, B 순서로 넣었을 때 B가 prefix cache에서 찾은 token 수. 0, 4, 8 가운데 하나다."""
    events = run_pool_example(num_gpu_blocks=num_gpu_blocks, c_len=c_len)
    return pool_event(events, "B 도착").hit_tokens


def block_bytes_table(
    block_sizes: tuple[int, ...] = (4, 16, 64), model: ModelConfig | None = None
) -> list[tuple[int, int, int]]:
    """block 크기마다 (block 크기, block 하나의 byte, layer 하나의 byte).

    예: Qwen3-0.6B(28 layer)에서 block 64 → (64, 7,340,032, 262,144). 7 MiB와 256 KiB다.
    """
    model = model or ModelConfig()
    # 모든 layer가 같은 모양이므로 layer 하나는 전체를 layer 수로 나눈 값이다.
    return [
        (size, model.kv_bytes_per_block(size), model.kv_bytes_per_block(size) // model.num_layers)
        for size in block_sizes
    ]
