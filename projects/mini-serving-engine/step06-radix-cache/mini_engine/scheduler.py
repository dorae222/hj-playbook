"""scheduler: token budget을 나누고, block이 모자라면 선점하고, waiting 요청은 남은 block부터 찾는다.

요청 하나가 받는 수와 순서의 규칙은 앞 단계와 같다.

    이번에 계산할 token 수 = min(쌓인 token 수 - 계산을 마친 token 수, 남은 token budget)

running 요청을 running 목록 순서대로 먼저 받고, 남은 budget으로 waiting 요청을 들어온 순서대로 받는다.

앞 단계(step03)에서 더한 것은 KV cache block이다.

1. running 요청은 token을 받기 전에 그만큼의 block을 받아야 한다(`KVCacheManager.allocate_slots`).
2. block을 받지 못하면 running 목록의 맨 뒤 요청을 꺼내 선점하고 다시 받아 본다. FCFS에서 그 요청은
   running 목록에 가장 늦게 들어간 맨 뒤 요청이다. 누가 곧 끝날지는 보지 않는다.
   꺼낸 요청이 block을 원한 요청 자신이면, 그 요청도 이번 step에는 받지 못하고 running 보기를 멈춘다.
3. 선점된 요청은 block을 모두 돌려주고, 계산을 마친 token 수가 0이 되어 waiting 맨 앞에 선다.
4. 이번 step에 선점이 하나라도 있으면 waiting 요청은 보지 않는다.
5. waiting 요청은 token 전체가 들어갈 block이 남아 있어야 받는다.

앞 단계(step04)에서 더한 것은 prefix cache hit이다. waiting 요청을 들이기 전에 앞 요청이 남긴 block을 hash로
찾고(`KVCacheManager.get_computed_blocks`), 찾은 token은 계산을 마친 것으로 두고 나머지만 계산한다.
선점됐다가 다시 들어온 요청도 같다. 돌려받은 block이 다른 요청에게 넘어가지 않고 남아 있으면 그만큼
다시 계산하지 않는다. 모두 넘어갔다면 앞 단계처럼 prompt와 출력을 합친 token 전체를 다시 계산한다.

step05에서 scheduler의 규칙은 바뀌지 않았다. 출력 token을 붙일 때 요청의 block hash도 함께
늘리고(`Request.append_output_token_ids`), KV cache manager에 hash 방식을 넘긴다.

이 단계(step06)에서도 규칙은 그대로다. KV cache manager를 둘 가운데 하나로 고를 수 있게 했다.
`prefix_cache="radix"`면 SGLang식 `RadixKVCacheManager`를 쓴다. 부르는 함수의 이름과 뜻이 같으므로
scheduler는 어느 쪽인지 모른 채 hit을 찾고 자리를 받는다.

짝이 되는 실제 코드: vLLM `Scheduler.schedule`, `Scheduler._preempt_request`, `Scheduler.update_from_output`
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/sched/scheduler.py#L748
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/sched/scheduler.py#L1012
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/sched/scheduler.py#L1117
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/sched/scheduler.py#L1985
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/sched/scheduler.py#L2564

실제 vLLM은 priority 정책이면 (priority, 도착 시각)이 가장 큰 요청을 내보내고, KV connector,
speculative decoding, 멀티모달 입력의 몫도 함께 센다. 선점됐다가 다시 들어온 요청은 CachedRequestData에
resumed로 싣는다. 여기서는 FCFS만 두고, 다시 들어온 요청은 처음 보는 요청처럼 token id를 모두 싣는다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from mini_engine.config import DEFAULT_PREFIX_CACHE, PrefixCacheKind
from mini_engine.kv_cache_manager import KVCacheManager
from mini_engine.kv_cache_utils import DEFAULT_HASH_ALGO, HashAlgo
from mini_engine.radix_kv_cache_manager import RadixKVCacheManager
from mini_engine.request import Request, RequestStatus


@dataclass
class NewRequestData:
    """처음 step을 받는 요청(또는 선점 뒤 다시 들어온 요청)의 정보. model runner는 이것으로 요청을 등록한다.

    Attributes:
        request_id: 요청 이름.
        prompt_token_ids: prompt token id 전부.
        num_computed_tokens: 이번 step 전에 계산을 마친 token 수. prefix cache hit한 token 수와 같다.
        block_ids: 이 요청이 받은 block id. 앞 block부터 token 0번 자리다.
        output_token_ids: 이미 낸 출력 token id. 처음 들어온 요청이면 비어 있고, 선점 뒤 다시 들어온
            요청이면 선점 전에 낸 출력이 들어 있다. model runner는 prompt 뒤에 이어 붙여 다시 계산한다.
    """

    request_id: str
    prompt_token_ids: list[int]
    num_computed_tokens: int
    block_ids: list[int] = field(default_factory=list)
    # 실제: 다시 들어온 요청은 CachedRequestData의 resumed_req_ids와 all_token_ids로 보낸다.
    output_token_ids: list[int] = field(default_factory=list)


@dataclass
class CachedRequestData:
    """이미 한 번 이상 step을 받은 요청들의 바뀐 값. token id는 싣지 않는다.

    Attributes:
        request_ids: 요청 이름 목록.
        num_computed_tokens: 요청마다 이번 step 전에 계산을 마친 token 수. request_ids와 길이가 같다.
        num_output_tokens: 요청마다 지금까지 나온 출력 token 수. request_ids와 길이가 같다.
        new_block_ids: 요청마다 이번 step에 새로 받은 block id. 없으면 빈 목록. request_ids와 길이가 같다.
    """

    request_ids: list[str] = field(default_factory=list)
    num_computed_tokens: list[int] = field(default_factory=list)
    num_output_tokens: list[int] = field(default_factory=list)
    new_block_ids: list[list[int]] = field(default_factory=list)


@dataclass
class SchedulerOutput:
    """scheduler가 step 하나에 대해 내린 결정.

    Attributes:
        num_scheduled_tokens: 요청 이름 → 이번 step에 계산할 token 수. 예: {"A": 1, "B": 1, "C": 1}.
        scheduled_new_reqs: 이번 step에 waiting에서 들어온 요청들.
        scheduled_cached_reqs: 이미 돌던 요청들.
        preempted_req_ids: 이번 step에 선점된 요청 이름. model runner는 이 요청의 상태를 지운다.
        preemptions: (block을 원한 요청, 선점된 요청) 쌍. 일어난 순서대로.
        prefix_hits: 이번 step에 waiting에서 들어온 요청 이름 → prefix cache hit한 token 수.

    불변식: total_num_scheduled_tokens <= max_num_batched_tokens.
    """

    num_scheduled_tokens: dict[str, int]
    scheduled_new_reqs: list[NewRequestData]
    scheduled_cached_reqs: CachedRequestData
    preempted_req_ids: list[str] = field(default_factory=list)
    # 실제: preempted_req_ids(집합)만 싣는다. 누가 원해서 나갔는지는 글의 표를 보이려고 더했다.
    preemptions: list[tuple[str, str]] = field(default_factory=list)
    # 실제: 요청마다의 hit은 싣지 않고 PrefixCacheStats로 모은다. 글의 표를 보이려고 더했다.
    prefix_hits: dict[str, int] = field(default_factory=dict)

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
class SchedulerStats:
    """engine이 돈 동안 쌓인 선점과 prefix cache 숫자.

    Attributes:
        num_preemptions: 선점 횟수. 실제 vLLM 로그의 Preemptions, Prometheus `vllm:num_preemptions`에 해당.
        num_discarded_tokens: 선점으로 버린 KV cache의 token 수(선점 순간의 num_computed_tokens 합).
        num_recomputed_tokens: 다시 들어온 요청이 이미 한 번 계산했던 위치를 다시 계산한 token 수.
        prefix_queries: waiting 요청을 들일 때 hash 표에서 찾아본 요청의 token 수 합.
        prefix_hits: 그 가운데 찾은 token 수 합. hit 비율 = prefix_hits / prefix_queries.

    실제: prefix_queries, prefix_hits는 PrefixCacheStats의 queries, hits에 해당한다.
    """

    num_preemptions: int = 0
    num_discarded_tokens: int = 0
    num_recomputed_tokens: int = 0
    prefix_queries: int = 0
    prefix_hits: int = 0


@dataclass
class _StepPlan:
    """schedule() 한 번 동안 쌓아 가는 값. running과 waiting을 나눠 보는 두 함수가 함께 쓴다.

    Attributes:
        token_budget: 이번 step에 아직 나눠 줄 수 있는 token 수. 0 이상.
        threshold: 요청 하나가 이번 step에 받는 수의 상한. 0이면 상한 없음.
        num_scheduled_tokens: 요청 이름 → 나눠 준 token 수. 나눠 준 순서가 곧 입력 행의 순서다.
        new_reqs: 이번 step에 waiting에서 들어온 요청들.
        cached: 이미 돌던 요청들의 바뀐 값.
        preemptions: (block을 원한 요청, 선점된 요청) 쌍.
        prefix_hits: waiting에서 들어온 요청 이름 → prefix cache hit한 token 수.
    """

    token_budget: int
    threshold: int = 0
    num_scheduled_tokens: dict[str, int] = field(default_factory=dict)
    new_reqs: list[NewRequestData] = field(default_factory=list)
    cached: CachedRequestData = field(default_factory=CachedRequestData)
    preemptions: list[tuple[str, str]] = field(default_factory=list)
    prefix_hits: dict[str, int] = field(default_factory=dict)

    def capped(self, num_tokens: int) -> int:
        """요청 하나가 원하는 수에 threshold 상한을 씌운다. 예: threshold 4, 원하는 수 10 → 4."""
        # 상한이 켜져 있으면 요청 하나가 그 이상 가져가지 못한다.
        if 0 < self.threshold < num_tokens:
            return self.threshold
        return num_tokens

    def take(self, req: Request, num_new_tokens: int) -> None:
        """req에게 num_new_tokens개를 나눠 준 것으로 적고 budget에서 뺀다."""
        self.num_scheduled_tokens[req.request_id] = num_new_tokens
        self.token_budget -= num_new_tokens


class Scheduler:
    """running 먼저, waiting은 들어온 순서대로 받고, block이 모자라면 running 맨 뒤를 선점하는 scheduler.

    Args:
        max_num_batched_tokens: 한 step의 token budget. 1 이상.
        num_gpu_blocks: KV cache 전체의 block 수(null block 포함). 2 이상.
        block_size: block 하나의 token 수. 1 이상.
        max_num_seqs: running 목록의 요청 수 상한. 1 이상.
        enable_chunked_prefill: prompt를 나눠 받을지.
        long_prefill_token_threshold: 요청 하나가 한 step에 받는 수의 상한. 0이면 끔.
        enable_prefix_caching: prefix caching을 켤지. 실제 vLLM 기본은 켬.
        hash_algo: block hash 방식. 기본 "sha256".
        prefix_cache: "hash"면 vLLM식 KVCacheManager, "radix"면 SGLang식 RadixKVCacheManager.

    불변식:
        - 한 step에 나눠 준 token 수의 합은 budget을 넘지 않는다.
        - running 요청은 KV cache에 이번 step 몫까지의 block을 모두 들고 있다.
        - 선점된 요청은 block을 하나도 들고 있지 않고, waiting 맨 앞에 있다.
        - 선점이 있던 step에는 waiting 요청이 running에 들어가지 않는다.

    예(선점 예제, 나눠 줄 block 11개, block 하나에 token 4개, budget 8):
        step 5 → {A: 1, B: 1, C: 1}. D가 block을 받지 못해 D 자신이 나간다.
        step 6 → {B: 1, C: 1, D: 1}. D가 돌려준 block이 남아 있어 4 token을 hit하고 1 token만 계산한다.
    """

    def __init__(
        self,
        max_num_batched_tokens: int,
        num_gpu_blocks: int,
        block_size: int,
        max_num_seqs: int = 256,
        enable_chunked_prefill: bool = True,
        long_prefill_token_threshold: int = 0,
        enable_prefix_caching: bool = True,
        hash_algo: HashAlgo = DEFAULT_HASH_ALGO,
        prefix_cache: PrefixCacheKind = DEFAULT_PREFIX_CACHE,
    ) -> None:
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_num_seqs = max_num_seqs
        self.enable_chunked_prefill = enable_chunked_prefill
        self.long_prefill_token_threshold = long_prefill_token_threshold
        # 실제: scheduler가 KVCacheManager를 만들어 들고 있다. block 수는 GPU 메모리를 재어 정한다.
        # 실제 vLLM에는 radix tree가 없다. 같은 scheduler로 두 방법을 견주려고 고르게 했다.
        self.kv_cache_manager: KVCacheManager | RadixKVCacheManager
        if prefix_cache == "radix":
            self.kv_cache_manager = RadixKVCacheManager(
                num_gpu_blocks, block_size, enable_prefix_caching
            )
        else:
            self.kv_cache_manager = KVCacheManager(
                num_gpu_blocks, block_size, enable_prefix_caching, hash_algo
            )
        # step을 받지 못한 요청. 앞에서 꺼낸다. 선점된 요청은 맨 앞에 다시 선다.
        self.waiting: list[Request] = []
        # step을 받아 도는 요청. running 목록에 들어간 순서를 지킨다.
        self.running: list[Request] = []
        # 이름으로 요청을 찾기 위한 표. update_from_output이 쓴다.
        self.requests: dict[str, Request] = {}
        self.stats = SchedulerStats()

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

        예: threshold 4, 요청 4개 → 4. threshold 4, 요청 1개 → 0.
        """
        # 실제: vLLM `_effective_long_prefill_threshold`(3441줄)와 같은 조건이다.
        num_eligible = len(self.running) + len(self.waiting)
        if not self.enable_chunked_prefill or num_eligible <= 1:
            return 0
        return self.long_prefill_token_threshold

    def schedule(self) -> SchedulerOutput:
        """이번 step에 요청마다 계산할 token 수와 block을 정하고, 정한 만큼 계산을 마친 것으로 올려 둔다.

        Returns:
            이번 step의 결정. 나눠 줄 token이 하나도 없으면 num_scheduled_tokens가 빈 dict다.
        """
        plan = _StepPlan(
            token_budget=self.max_num_batched_tokens,
            threshold=self.effective_long_prefill_threshold(),
        )
        # 1) running 요청부터 목록 순서대로 받는다. block이 모자라면 여기서 선점이 일어난다.
        self._schedule_running(plan)
        # 2) 이번 step에 선점이 없었을 때만 waiting 요청을 받는다.
        #    방금 block이 모자랐는데 새 요청을 들이면 곧 또 선점이 일어나기 때문이다.
        if not plan.preemptions:
            self._schedule_waiting(plan)
        output = SchedulerOutput(
            plan.num_scheduled_tokens,
            plan.new_reqs,
            plan.cached,
            preempted_req_ids=[victim for _, victim in plan.preemptions],
            preemptions=list(plan.preemptions),
            prefix_hits=dict(plan.prefix_hits),
        )
        self._update_after_schedule(output)
        return output

    def _schedule_running(self, plan: _StepPlan) -> None:
        """running 요청에게 running 목록 순서대로 token과 block을 나눠 준다."""
        # 선점으로 running 목록의 길이가 줄어들 수 있어 for 대신 번호로 돈다.
        req_index = 0
        while req_index < len(self.running) and plan.token_budget > 0:
            req = self.running[req_index]
            num_new_tokens = min(plan.capped(req.num_tokens_to_compute), plan.token_budget)
            if num_new_tokens == 0:
                req_index += 1
                continue
            new_blocks = self._allocate_or_preempt(req, num_new_tokens, plan)
            # 자기 자신이 선점됐으면 running 보기를 멈춘다. 뒤에는 이미 아무도 없다.
            if new_blocks is None:
                break
            plan.take(req, num_new_tokens)
            # 이미 아는 요청이므로 token id 없이 바뀐 값만 싣는다.
            plan.cached.request_ids.append(req.request_id)
            plan.cached.num_computed_tokens.append(req.num_computed_tokens)
            plan.cached.num_output_tokens.append(req.num_output_tokens)
            plan.cached.new_block_ids.append(new_blocks)
            req_index += 1

    def _allocate_or_preempt(
        self, req: Request, num_new_tokens: int, plan: _StepPlan
    ) -> list[int] | None:
        """req의 block을 받는다. 모자라면 running 맨 뒤를 하나씩 선점하며 다시 받아 본다.

        Returns:
            새로 받은 block id 목록. req 자신이 선점됐으면 None.
        """
        while True:
            new_blocks = self.kv_cache_manager.allocate_slots(req, num_new_tokens)
            if new_blocks is not None:
                return new_blocks
            # FCFS: running 목록의 맨 뒤, 곧 running에 가장 늦게 들어간 요청을 꺼낸다.
            # 실제: priority 정책이면 max(self.running, key=(priority, arrival_time))를 꺼낸다.
            victim = self.running.pop()
            self._preempt_request(victim)
            plan.preemptions.append((req.request_id, victim.request_id))
            # 꺼낸 요청이 자기 자신이면 더 돌려받을 곳이 없다.
            if victim is req:
                return None

    def _preempt_request(self, req: Request) -> None:
        """req의 block을 모두 돌려받고, 계산을 마친 token 수를 0으로 두고, waiting 맨 앞에 세운다."""
        self.stats.num_preemptions += 1
        # 버린 KV cache의 token 수. 다시 들어오면 이만큼을 다시 계산한다.
        self.stats.num_discarded_tokens += req.num_computed_tokens
        self.kv_cache_manager.free(req)
        req.status = RequestStatus.PREEMPTED
        req.num_computed_tokens = 0
        req.num_preemptions += 1
        # 이미 낸 출력 token은 지우지 않는다. 다시 들어오면 prompt와 출력을 이어 계산한다.
        # 실제: waiting.prepend_request(request). 맨 앞에 서므로 다음에 가장 먼저 들어온다.
        self.waiting.insert(0, req)

    def _schedule_waiting(self, plan: _StepPlan) -> None:
        """남은 budget과 block으로 waiting 요청을 앞에서부터 running 목록 맨 뒤로 옮긴다."""
        while self.waiting and plan.token_budget > 0:
            # running 목록이 꽉 찼으면 새 요청을 들이지 않는다.
            if len(self.running) >= self.max_num_seqs:
                break
            req = self.waiting[0]
            # 앞 요청이 남긴 block을 먼저 찾는다. 찾은 token은 계산하지 않는다.
            hit_blocks, num_hit = self.kv_cache_manager.get_computed_blocks(req)
            num_new_tokens = plan.capped(req.num_tokens - num_hit)
            # chunked prefill이 꺼져 있으면 prompt를 나누지 않는다. 통째로 들어가지 않으면 멈춘다.
            if not self.enable_chunked_prefill and num_new_tokens > plan.token_budget:
                break
            num_new_tokens = min(num_new_tokens, plan.token_budget)
            # 요청의 token 전체가 들어갈 block이 남아 있어야 들인다. 아니면 뒤 요청도 보지 않는다.
            new_blocks = self.kv_cache_manager.allocate_slots(
                req, num_new_tokens, hit_blocks, full_sequence_must_fit=True
            )
            if new_blocks is None:
                break
            self.waiting.pop(0)
            self._record_prefix_hit(req, num_hit, plan)
            plan.take(req, num_new_tokens)
            # waiting에서 나온 요청은 running 목록의 맨 뒤에 붙는다. 선점됐던 요청도 맨 뒤다.
            req.status = RequestStatus.RUNNING
            self.running.append(req)
            plan.new_reqs.append(
                NewRequestData(
                    req.request_id,
                    list(req.prompt_token_ids),
                    req.num_computed_tokens,
                    block_ids=self.kv_cache_manager.get_block_ids(req.request_id),
                    output_token_ids=list(req.output_token_ids),
                )
            )

    def _record_prefix_hit(self, req: Request, num_hit: int, plan: _StepPlan) -> None:
        """들인 요청의 hit을 계산을 마친 token으로 두고 통계에 더한다."""
        # 실제: 들이기로 정한 뒤에 request.num_computed_tokens = num_computed_tokens로 둔다.
        req.num_computed_tokens = num_hit
        plan.prefix_hits[req.request_id] = num_hit
        # 실제: 선점됐다 다시 들어온 요청은 PrefixCacheStats.preempted_*로 따로 센다. 여기서는 함께 센다.
        self.stats.prefix_queries += req.num_tokens
        self.stats.prefix_hits += num_hit

    def _update_after_schedule(self, output: SchedulerOutput) -> None:
        """나눠 준 token 수만큼 num_computed_tokens를 올리고, 다시 계산한 token 수를 센다."""
        # 실제: vLLM도 schedule() 안에서, 모델을 돌리기 전에 이 일을 한다(2033줄).
        for req_id, n in output.num_scheduled_tokens.items():
            req = self.requests[req_id]
            # 이미 한 번 KV cache에 적었던 위치를 다시 계산하는 몫. 선점된 적 없으면 0이다.
            redo = min(n, max(0, req.max_num_computed_tokens - req.num_computed_tokens))
            self.stats.num_recomputed_tokens += redo
            req.num_computed_tokens += n
            req.max_num_computed_tokens = max(req.max_num_computed_tokens, req.num_computed_tokens)

    def update_from_output(
        self, output: SchedulerOutput, sampled_token_ids: dict[str, list[int]]
    ) -> list[EngineCoreOutput]:
        """model runner가 sample한 token을 요청에 붙이고, 다 끝난 요청의 block을 돌려받는다.

        Args:
            output: 이번 step의 scheduler 결정.
            sampled_token_ids: 요청 이름 → 이번 step에 나온 token id 목록.

        Returns:
            이번 step에 들어간 요청마다 EngineCoreOutput 하나.
        """
        outputs: list[EngineCoreOutput] = []
        for req_id in output.num_scheduled_tokens:
            req = self.requests[req_id]
            new_ids = sampled_token_ids.get(req_id, [])
            req.append_output_token_ids(new_ids)
            finished = req.is_finished()
            if finished:
                req.status = RequestStatus.FINISHED
                self.running.remove(req)
                # 끝난 요청의 block은 바로 빈 block 줄로 돌아간다. 다음 step부터 다른 요청이 쓴다.
                self.kv_cache_manager.free(req)
                del self.requests[req_id]
            outputs.append(EngineCoreOutput(req_id, new_ids, finished))
        return outputs
