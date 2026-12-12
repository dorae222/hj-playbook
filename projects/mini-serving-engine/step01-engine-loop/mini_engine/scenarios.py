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
