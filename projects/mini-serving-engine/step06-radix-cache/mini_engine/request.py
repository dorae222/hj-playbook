"""요청 하나의 상태.

engine core는 요청을 문장이 아니라 token id의 목록으로만 안다. 요청 하나가 들고 다니는 값은 셋이다.
- 지금까지 쌓인 token: prompt token + 지금까지 나온 출력 token
- 계산을 마친 token 수(`num_computed_tokens`): 그 가운데 KV cache에 Key·Value가 적힌 수
- 상태: 기다리는 중(WAITING), 도는 중(RUNNING), 선점됨(PREEMPTED), 끝남(FINISHED)

scheduler는 이 두 수의 차이만 보고 이번 step에 계산할 token 수를 정한다.

앞 단계(step04)에서 waiting 요청의 계산을 마친 token 수가 prefix cache hit한 token 수에서 시작하게 했다.
이 단계(step05)에서는 요청이 자기 block hash 목록(`block_hashes`)을 들고 다닌다. 요청이 만들어질 때 꽉 찬
block의 hash를 만들고, 출력 token이 붙어 block이 새로 꽉 찰 때마다 그 block의 hash만 더한다.
hash에 들어가는 extra key(LoRA, cache_salt)도 요청이 든다.

짝이 되는 실제 코드: vLLM `Request`(block_hashes, update_block_hashes, get_max_cache_hit_length)
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/request.py#L63

실제 vLLM의 Request는 sampling 설정, 멀티모달 입력, 끝난 까닭 같은 값을 더 든다. LoRA는 LoRARequest 객체로
든다. 여기서는 token 수를 세는 데 필요한 값과, hash에 넣을 (LoRA 이름, 경로)와 cache_salt만 둔다.
"""

from __future__ import annotations

import enum
from collections.abc import Callable
from dataclasses import dataclass, field

# block hash의 타입. kv_cache_utils.BlockHash와 같다(순환 import를 피하려고 여기서도 적는다).
BlockHash = bytes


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
        cache_salt: 첫 block hash에 넣을 값. 같은 salt를 붙인 요청끼리만 cache를 나눠 쓴다. 없으면 None.
        lora: (LoRA 이름, 경로). 모든 block hash에 들어간다. LoRA가 없으면 None.
        block_hashes: 꽉 찬 block마다의 hash(32바이트). 길이는 num_tokens // block_size.
        block_hasher: 새로 꽉 찬 block의 hash를 만드는 함수. KV cache manager가 처음 볼 때 붙인다.

    불변식:
        0 <= num_computed_tokens <= num_tokens
        num_computed_tokens <= max_num_computed_tokens
        len(output_token_ids) <= max_tokens
        block_hasher가 있으면 len(block_hashes) == num_tokens // block_size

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
    cache_salt: str | None = None
    lora: tuple[str, str] | None = None
    block_hashes: list[BlockHash] = field(default_factory=list, repr=False)
    block_hasher: Callable[[Request], list[BlockHash]] | None = field(default=None, repr=False)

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

    def set_block_hasher(self, block_hasher: Callable[[Request], list[BlockHash]]) -> None:
        """hash 함수를 붙이고 지금까지 꽉 찬 block의 hash를 만든다. 이미 붙어 있으면 그대로 둔다."""
        # 실제: EngineCore가 Request를 만들 때 block_hasher를 넘기고 __init__에서 update_block_hashes를 부른다.
        if self.block_hasher is None:
            self.block_hasher = block_hasher
            self.update_block_hashes()

    def update_block_hashes(self) -> None:
        """새로 꽉 찬 block의 hash만 block_hashes 뒤에 붙인다."""
        if self.block_hasher is not None:
            self.block_hashes.extend(self.block_hasher(self))

    def append_output_token_ids(self, token_ids: list[int]) -> None:
        """출력 token을 붙이고, 그 때문에 꽉 찬 block이 생기면 hash를 더한다."""
        # 실제: Request.append_output_token_ids도 끝에서 update_block_hashes를 부른다(request.py 305줄).
        self.output_token_ids.extend(token_ids)
        self.update_block_hashes()

    def get_max_cache_hit_length(self) -> int:
        """prefix cache hit으로 인정할 token 수의 최댓값(찾는 길이의 상한). token 수 - 1이다."""
        # 실제: "The last token is always recomputed to produce logits."(request.py 361줄)
        return self.num_tokens - 1
