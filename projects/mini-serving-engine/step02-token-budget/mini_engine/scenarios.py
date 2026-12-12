"""글의 예제를 이 패키지로 돌리는 함수들. 테스트, 노트북, `python -m mini_engine`이 함께 쓴다.

짝이 되는 실제 코드: 없음. 실제 vLLM에서 같은 값을 보려면 scheduler에 로그를 넣어야 한다.
"""

from __future__ import annotations

from mini_engine.api_server import ToyTokenizer
from mini_engine.config import EngineConfig
from mini_engine.engine_core import EngineCore, StepRecord
from mini_engine.request import Request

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


def warm_up_decoding(core: EngineCore, names: list[str], prompt_len: int) -> None:
    """이름마다 prompt_len token짜리 요청을 넣고, 모두가 첫 token을 낼 때까지 따로 돌린다.

    이 준비 step은 기록에서 지우고 budget도 원래 값으로 돌려놓는다. 그래서 다음에 돌리는 step이
    글의 "step 1"이 된다.

    Args:
        core: 요청을 넣을 engine core.
        names: 요청 이름 목록. 이 순서대로 running 목록에 들어간다.
        prompt_len: 요청마다의 prompt token 수. 1 이상.
    """
    budget = core.scheduler.max_num_batched_tokens
    # 준비 step 하나에 모든 prompt가 들어가게 budget을 잠시 늘린다.
    core.scheduler.max_num_batched_tokens = max(budget, prompt_len * len(names))
    for name in names:
        core.add_request(Request(name, make_prompt_ids(prompt_len), LONG_MAX_TOKENS))
    core.step()
    core.scheduler.max_num_batched_tokens = budget
    core.history.clear()


def make_example_core(
    budget: int = EXAMPLE_BUDGET, enable_chunked_prefill: bool = True, threshold: int = 0
) -> EngineCore:
    """글의 예제 상태(running A, B는 decode 중, waiting C, D)를 만든 engine core를 돌려준다.

    Args:
        budget: token budget. 1 이상. 글의 기본 예제는 8.
        enable_chunked_prefill: chunked prefill을 켤지.
        threshold: long_prefill_token_threshold. 0이면 끔.

    예:
        >>> core = make_example_core()
        >>> core.step(); core.history[0].num_scheduled_tokens
        {'A': 1, 'B': 1, 'C': 6}
    """
    cfg = EngineConfig(
        max_num_batched_tokens=budget,
        enable_chunked_prefill=enable_chunked_prefill,
        long_prefill_token_threshold=threshold,
    )
    core = EngineCore(cfg)
    warm_up_decoding(core, ["A", "B"], DECODING_PROMPT_LEN)
    for name, n in WAITING_PROMPT_LENS.items():
        core.add_request(Request(name, make_prompt_ids(n), LONG_MAX_TOKENS))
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
    """그 step이 끝난 뒤 KV cache에 든 token 수(이번 step에 들어간 요청들의 합)."""
    return sum(record.kv_len.values())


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
