"""scheduler: 이번 step의 token budget을 여러 요청에게 어떤 순서로 나눠 줄지 정한다.

요청 하나가 받는 수의 규칙은 앞 단계와 같다.

    이번에 계산할 token 수 = min(쌓인 token 수 - 계산을 마친 token 수, 남은 token budget)

이 단계에서 더한 것은 순서와 손잡이 셋이다.

1. 순서: running 목록의 요청부터 목록 순서대로 받고, 남은 budget으로 waiting 요청을 들어온 순서(FCFS)대로 받는다.
   decode 중인 요청은 보통 1 token씩이라 먼저 받아도 budget을 조금만 쓴다. 남은 몫이 새 prompt로 간다.
2. enable_chunked_prefill: 끄면 남은 budget에 prompt가 통째로 들어가지 않는 waiting 요청에서 멈추고,
   그 뒤 요청도 이번 step에는 보지 않는다.
3. long_prefill_token_threshold: 요청 하나가 한 step에 받는 수의 상한. 긴 prompt 하나가 budget을 다 가져가
   뒤 요청의 첫 token이 늦어지는 것을 막는다. chunked prefill이 켜져 있고 요청이 둘 이상일 때만 쓴다.
4. max_num_seqs: running 목록이 이 수에 닿으면 waiting 요청을 더 받지 않는다.

scheduler는 결과를 `SchedulerOutput`에 담아 model runner에 넘긴다. 처음 보는 요청은 prompt token id를
모두 싣고(`NewRequestData`), 이미 아는 요청은 바뀐 값(계산을 마친 token 수 같은)만 싣는다(`CachedRequestData`).

짝이 되는 실제 코드: vLLM `Scheduler.schedule`, `Scheduler._update_after_schedule`, `Scheduler.update_from_output`
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/sched/scheduler.py#L748
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/sched/scheduler.py#L2033
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/sched/scheduler.py#L2564

실제 vLLM의 scheduler는 KV cache block을 받고, 모자라면 요청을 내보내고, speculative decoding과
멀티모달 입력의 몫도 함께 센다. 여기서는 token budget과 위 손잡이만 본다. KV cache는 다음 단계에서 더한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from mini_engine.request import Request, RequestStatus


@dataclass
class NewRequestData:
    """처음 step을 받는 요청의 정보. model runner는 이것으로 요청을 처음 등록한다.

    Attributes:
        request_id: 요청 이름.
        prompt_token_ids: prompt token id 전부. 이 요청에 대해 token id가 넘어가는 것은 이때뿐이다.
        num_computed_tokens: 이번 step 전에 계산을 마친 token 수. 이 단계에서는 늘 0이다.
    """

    request_id: str
    prompt_token_ids: list[int]
    num_computed_tokens: int


@dataclass
class CachedRequestData:
    """이미 한 번 이상 step을 받은 요청들의 바뀐 값. token id는 싣지 않는다.

    model runner는 앞 step에 자기가 sample한 token을 이미 알고 있으므로, scheduler는 몇 번째 위치부터
    계산할지(`num_computed_tokens`)와 출력 token 수만 알려 주면 된다.

    Attributes:
        request_ids: 요청 이름 목록.
        num_computed_tokens: 요청마다 이번 step 전에 계산을 마친 token 수. request_ids와 길이가 같다.
        num_output_tokens: 요청마다 지금까지 나온 출력 token 수. request_ids와 길이가 같다.
    """

    # 실제: 새로 받은 block id(new_block_ids)도 싣는다. block은 셋째 단계부터 나온다.
    request_ids: list[str] = field(default_factory=list)
    num_computed_tokens: list[int] = field(default_factory=list)
    num_output_tokens: list[int] = field(default_factory=list)


@dataclass
class SchedulerOutput:
    """scheduler가 step 하나에 대해 내린 결정.

    Attributes:
        num_scheduled_tokens: 요청 이름 → 이번 step에 계산할 token 수. 예: {"req-0": 5}.
        scheduled_new_reqs: 이번 step에 처음 들어온 요청들.
        scheduled_cached_reqs: 이미 돌던 요청들.

    불변식: total_num_scheduled_tokens <= max_num_batched_tokens.
    """

    num_scheduled_tokens: dict[str, int]
    scheduled_new_reqs: list[NewRequestData]
    scheduled_cached_reqs: CachedRequestData

    @property
    def total_num_scheduled_tokens(self) -> int:
        """이번 step에 모델이 계산할 token 수의 합. 모델 입력의 행 수와 같다."""
        return sum(self.num_scheduled_tokens.values())


@dataclass
class EngineCoreOutput:
    """step 하나가 끝난 뒤 요청 하나에 대해 API server로 돌려보내는 값.

    Attributes:
        request_id: 요청 이름.
        new_token_ids: 이번 step에 새로 나온 출력 token id. 하나 또는 없음(prompt를 아직 계산 중이면).
        finished: 이 요청이 이번 step으로 끝났으면 True.
    """

    request_id: str
    new_token_ids: list[int]
    finished: bool


@dataclass
class _StepPlan:
    """schedule() 한 번 동안 쌓아 가는 값. running과 waiting을 나눠 보는 두 함수가 함께 쓴다.

    Attributes:
        token_budget: 이번 step에 아직 나눠 줄 수 있는 token 수. 0 이상.
        threshold: 요청 하나가 이번 step에 받는 수의 상한. 0이면 상한 없음.
        num_scheduled_tokens: 요청 이름 → 나눠 준 token 수. 나눠 준 순서가 곧 입력 행의 순서다.
        new_reqs: 이번 step에 처음 들어온 요청들.
        cached: 이미 돌던 요청들의 바뀐 값.
    """

    token_budget: int
    threshold: int = 0
    num_scheduled_tokens: dict[str, int] = field(default_factory=dict)
    new_reqs: list[NewRequestData] = field(default_factory=list)
    cached: CachedRequestData = field(default_factory=CachedRequestData)

    def capped(self, num_tokens: int) -> int:
        """요청 하나가 원하는 수에 threshold 상한을 씌운다. 예: threshold 4, 원하는 수 10 → 4."""
        # 상한이 켜져 있으면 요청 하나가 그 이상 가져가지 못한다.
        if 0 < self.threshold < num_tokens:
            return self.threshold
        return num_tokens


class Scheduler:
    """running 요청을 먼저, waiting 요청을 들어온 순서대로 받아 token budget을 나누는 scheduler.

    Args:
        max_num_batched_tokens: 한 step의 token budget. 1 이상.
        max_num_seqs: running 목록의 요청 수 상한. 1 이상.
        enable_chunked_prefill: prompt를 나눠 받을지.
        long_prefill_token_threshold: 요청 하나가 한 step에 받는 수의 상한. 0이면 끔.

    불변식:
        - 한 step에 나눠 준 token 수의 합은 budget을 넘지 않는다.
        - 요청 하나가 받는 수는 그 요청이 아직 계산하지 않은 token 수를 넘지 않는다.
        - running 목록의 요청 수는 max_num_seqs를 넘지 않는다.
        - running 목록의 순서는 running에 들어간 순서다.

    예(글의 예제, budget 8): running A, B는 decode 중(1 token씩), waiting C(prompt 10), D(prompt 3)
        step 1 → {A: 1, B: 1, C: 6}, step 2 → {A: 1, B: 1, C: 4, D: 2}
    """

    def __init__(
        self,
        max_num_batched_tokens: int,
        max_num_seqs: int = 256,
        enable_chunked_prefill: bool = True,
        long_prefill_token_threshold: int = 0,
    ) -> None:
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_num_seqs = max_num_seqs
        self.enable_chunked_prefill = enable_chunked_prefill
        self.long_prefill_token_threshold = long_prefill_token_threshold
        # 아직 한 번도 step을 받지 못한 요청. 들어온 순서대로 앞에서 꺼낸다(FCFS).
        self.waiting: list[Request] = []
        # step을 받아 도는 요청. running 목록에 들어간 순서를 지킨다.
        self.running: list[Request] = []
        # 이름으로 요청을 찾기 위한 표. update_from_output이 쓴다.
        self.requests: dict[str, Request] = {}

    def add_request(self, request: Request) -> None:
        """새 요청을 waiting 맨 뒤에 붙인다."""
        self.waiting.append(request)
        self.requests[request.request_id] = request

    def has_unfinished_requests(self) -> bool:
        """아직 끝나지 않은 요청이 하나라도 있으면 True. step 루프를 멈출지 이것으로 정한다."""
        return bool(self.waiting or self.running)

    def effective_long_prefill_threshold(self) -> int:
        """이번 step에 실제로 쓸 요청 하나의 상한. 0이면 상한 없음.

        chunked prefill이 꺼져 있거나 요청(running + waiting)이 하나뿐이면 0을 돌려준다.
        요청이 하나뿐이면 budget을 나눌 상대가 없으므로 상한을 둘 까닭이 없다.

        예: threshold 4, 요청 4개 → 4. threshold 4, 요청 1개 → 0.
        """
        # 실제: vLLM `_effective_long_prefill_threshold`(3441줄)와 같은 조건이다.
        # 실제: adaptive 설정을 켜면 budget / 요청 수보다 작아지지 않게 올린다. 여기서는 뺐다.
        num_eligible = len(self.running) + len(self.waiting)
        if not self.enable_chunked_prefill or num_eligible <= 1:
            return 0
        return self.long_prefill_token_threshold

    def schedule(self) -> SchedulerOutput:
        """이번 step에 요청마다 계산할 token 수를 정하고, 정한 만큼 계산을 마친 것으로 미리 올려 둔다.

        Returns:
            이번 step의 결정. 나눠 줄 token이 하나도 없으면 num_scheduled_tokens가 빈 dict다.

        예: 위 class docstring의 글 예제.
        """
        plan = _StepPlan(
            token_budget=self.max_num_batched_tokens,
            threshold=self.effective_long_prefill_threshold(),
        )
        # 1) running 요청부터 목록 순서대로 받는다.
        #    decode 중인 요청은 1 token씩이라 먼저 받아도 budget을 조금만 쓴다.
        self._schedule_running(plan)
        # 2) 남은 budget으로 waiting 요청을 들어온 순서대로 받는다.
        self._schedule_waiting(plan)
        output = SchedulerOutput(plan.num_scheduled_tokens, plan.new_reqs, plan.cached)
        # 모델을 돌리기 전에, 나눠 준 만큼 계산을 마친 것으로 올려 둔다.
        # 그래야 다음 step의 scheduler가 같은 위치를 다시 나눠 주지 않는다.
        self._update_after_schedule(output)
        return output

    def _schedule_running(self, plan: _StepPlan) -> None:
        """running 요청에게 running 목록 순서대로 token을 나눠 준다."""
        for req in self.running:
            # budget을 다 쓰면 뒤의 요청은 이번 step에 받지 못한다.
            if plan.token_budget == 0:
                break
            # running 요청은 chunked prefill 설정과 상관없이 남은 budget에 맞춰 자른다.
            num_new_tokens = min(plan.capped(req.num_tokens_to_compute), plan.token_budget)
            if num_new_tokens == 0:
                continue
            plan.num_scheduled_tokens[req.request_id] = num_new_tokens
            plan.token_budget -= num_new_tokens
            # 이미 아는 요청이므로 token id 없이 바뀐 값만 싣는다.
            plan.cached.request_ids.append(req.request_id)
            plan.cached.num_computed_tokens.append(req.num_computed_tokens)
            plan.cached.num_output_tokens.append(req.num_output_tokens)

    def _schedule_waiting(self, plan: _StepPlan) -> None:
        """남은 budget으로 waiting 요청을 앞에서부터 running 목록 맨 뒤로 옮긴다."""
        while self.waiting and plan.token_budget > 0:
            # running 목록이 꽉 찼으면 새 요청을 들이지 않는다.
            if len(self.running) >= self.max_num_seqs:
                break
            req = self.waiting[0]
            num_new_tokens = plan.capped(req.num_tokens_to_compute)
            # chunked prefill이 꺼져 있으면 prompt를 나누지 않는다. 통째로 들어가지 않으면 여기서 멈춘다.
            # 맨 앞 요청이 멈추면 그 뒤의 짧은 요청도 이번 step에는 보지 않는다(FCFS를 지킨다).
            if not self.enable_chunked_prefill and num_new_tokens > plan.token_budget:
                break
            # prompt가 남은 budget보다 길면 이번 step에는 앞부분만 받는다(chunked prefill).
            num_new_tokens = min(num_new_tokens, plan.token_budget)
            self.waiting.pop(0)
            plan.num_scheduled_tokens[req.request_id] = num_new_tokens
            plan.token_budget -= num_new_tokens
            # waiting에서 나온 요청은 running 목록의 맨 뒤에 붙는다.
            req.status = RequestStatus.RUNNING
            self.running.append(req)
            # 처음 보는 요청이므로 prompt token id를 모두 싣는다.
            plan.new_reqs.append(
                NewRequestData(req.request_id, list(req.prompt_token_ids), req.num_computed_tokens)
            )

    def _update_after_schedule(self, output: SchedulerOutput) -> None:
        """나눠 준 token 수만큼 요청마다 num_computed_tokens를 올린다."""
        # 실제: vLLM도 schedule() 안에서, 모델을 돌리기 전에 이 일을 한다(2033줄).
        for req_id, n in output.num_scheduled_tokens.items():
            self.requests[req_id].num_computed_tokens += n

    def update_from_output(
        self, output: SchedulerOutput, sampled_token_ids: dict[str, list[int]]
    ) -> list[EngineCoreOutput]:
        """model runner가 sample한 token을 요청에 붙이고, 다 끝난 요청을 running에서 뺀다.

        Args:
            output: 이번 step의 scheduler 결정.
            sampled_token_ids: 요청 이름 → 이번 step에 나온 token id 목록.
                prompt를 아직 다 계산하지 못한 요청은 빈 목록이다.

        Returns:
            이번 step에 들어간 요청마다 EngineCoreOutput 하나.
        """
        outputs: list[EngineCoreOutput] = []
        for req_id in output.num_scheduled_tokens:
            req = self.requests[req_id]
            new_ids = sampled_token_ids.get(req_id, [])
            # 나온 token은 다음 step의 입력이 된다. 그래서 쌓인 token 수가 1 늘고,
            # 계산을 마친 token 수와 1 차이가 나 다음 step에 1개를 받게 된다.
            req.output_token_ids.extend(new_ids)
            finished = req.is_finished()
            if finished:
                req.status = RequestStatus.FINISHED
                self.running.remove(req)
                del self.requests[req_id]
            outputs.append(EngineCoreOutput(req_id, new_ids, finished))
        return outputs
