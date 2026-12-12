"""요청 하나의 상태.

engine core는 요청을 문장이 아니라 token id의 목록으로만 안다. 요청 하나가 들고 다니는 값은 셋이다.
- 지금까지 쌓인 token: prompt token + 지금까지 나온 출력 token
- 계산을 마친 token 수(`num_computed_tokens`): 그 가운데 KV cache에 Key·Value가 적힌 수
- 상태: 기다리는 중(WAITING), 도는 중(RUNNING), 선점됨(PREEMPTED), 끝남(FINISHED)

scheduler는 이 두 수의 차이만 보고 이번 step에 계산할 token 수를 정한다.

선점된 요청은 계산을 마친 token 수가 0으로 돌아가지만, 이미 낸 출력 token은 그대로 든다(앞 단계).
이 단계에서는 waiting에서 들어오는 요청의 계산을 마친 token 수가 prefix cache hit한 token 수에서 시작한다.
돌려준 block이 다른 요청에게 넘어가지 않고 남아 있으면, 선점된 요청도 그만큼 다시 계산하지 않는다.

짝이 되는 실제 코드: vLLM `Request`, `RequestStatus`
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/request.py#L63

실제 vLLM의 Request는 sampling 설정, LoRA, 멀티모달 입력, block hash, 끝난 까닭 같은 값을 더 든다.
여기서는 token 수를 세는 데 필요한 값만 둔다.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field


class RequestStatus(enum.Enum):
    """요청이 지금 어느 줄에 있는지.

    WAITING은 아직 한 번도 step을 받지 못한 요청, RUNNING은 step을 받아 도는 요청,
    PREEMPTED는 block을 모두 돌려주고 waiting 맨 앞에서 다시 기다리는 요청,
    FINISHED는 출력 token을 max_tokens개 모두 낸 요청이다.
    """

    WAITING = "waiting"
    RUNNING = "running"
    PREEMPTED = "preempted"
    # 실제: FINISHED_STOPPED, FINISHED_LENGTH_CAPPED, FINISHED_ABORTED처럼 끝난 까닭을 나눈다.
    FINISHED = "finished"


@dataclass
class Request:
    """engine core 안의 요청 하나.

    Attributes:
        request_id: 요청 이름(예: "req-0").
        prompt_token_ids: prompt의 token id 목록. 길이 1 이상.
        max_tokens: 낼 출력 token 수. 1 이상.
        output_token_ids: 지금까지 나온 출력 token id. 처음에는 비어 있다.
        num_computed_tokens: KV cache에 Key·Value를 적은 token 수. 0 이상 num_tokens 이하.
        status: 지금 상태.
        num_preemptions: 이 요청이 선점된 횟수. 0 이상.
        max_num_computed_tokens: 지금까지 KV cache에 적었던 token 수의 최댓값. 선점 뒤 다시 계산하는
            token 수를 세는 데 쓴다. 실제 vLLM Request에는 없고, 재계산을 보이려고 더했다.

    불변식:
        0 <= num_computed_tokens <= num_tokens
        num_computed_tokens <= max_num_computed_tokens
        len(output_token_ids) <= max_tokens

    예:
        >>> r = Request("req-0", [785, 6722, 315, 9625, 374], max_tokens=3)
        >>> r.num_tokens, r.num_computed_tokens, r.num_tokens_to_compute
        (5, 0, 5)
    """

    request_id: str
    prompt_token_ids: list[int]
    max_tokens: int
    output_token_ids: list[int] = field(default_factory=list)
    num_computed_tokens: int = 0
    status: RequestStatus = RequestStatus.WAITING
    num_preemptions: int = 0
    max_num_computed_tokens: int = 0

    def __post_init__(self) -> None:
        # 빈 prompt는 마지막 위치가 없어 logits를 만들 수 없다.
        if not self.prompt_token_ids:
            raise ValueError("prompt는 token이 하나 이상이어야 한다")
        if self.max_tokens < 1:
            raise ValueError("max_tokens는 1 이상이어야 한다")

    @property
    def num_prompt_tokens(self) -> int:
        """prompt token 수."""
        return len(self.prompt_token_ids)

    @property
    def num_output_tokens(self) -> int:
        """지금까지 나온 출력 token 수."""
        return len(self.output_token_ids)

    @property
    def num_tokens(self) -> int:
        """지금까지 쌓인 token 수(prompt + 출력)."""
        return self.num_prompt_tokens + self.num_output_tokens

    @property
    def all_token_ids(self) -> list[int]:
        """prompt token 뒤에 출력 token을 이은 목록. 길이는 num_tokens."""
        return self.prompt_token_ids + self.output_token_ids

    @property
    def num_tokens_to_compute(self) -> int:
        """아직 KV cache에 적지 않은 token 수. scheduler가 이번 step에 줄 수 있는 최대값이다."""
        return self.num_tokens - self.num_computed_tokens

    def is_finished(self) -> bool:
        """출력 token을 max_tokens개 모두 냈으면 True."""
        # 실제: stop 문자열, EOS token, abort로도 끝난다. 여기서는 길이만 본다.
        return self.num_output_tokens >= self.max_tokens
