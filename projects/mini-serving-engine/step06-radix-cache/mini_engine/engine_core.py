"""engine core: step 하나 = schedule → execute_model → sample_tokens → update_from_output.

engine core는 문장을 모른다. token id로 된 요청을 받아 step 루프를 돌리고, step마다 요청별로
새 token id를 하나씩(또는 0개) 돌려준다. 문장으로 바꾸는 일은 API server가 한다.

    while 끝나지 않은 요청이 있다:
        scheduler_output = scheduler.schedule()          # 누구에게 token 몇 개
        model_runner.execute_model(scheduler_output)     # 모델 forward, KV cache 적기
        sampled = model_runner.sample_tokens()           # 다음 token 고르기
        scheduler.update_from_output(scheduler_output, sampled)  # 요청에 token 붙이기

짝이 되는 실제 코드: vLLM `EngineCore.step`
https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/engine/core.py#L713

실제 vLLM의 engine core는 따로 된 프로세스에서 돌고, ZMQ로 API server와 요청과 출력을 주고받는다.
GPU가 여럿이면 executor가 worker 프로세스들에게 일을 나눈다.
여기서는 같은 프로세스 안의 객체이고, model runner를 직접 부른다.

앞 단계에서 KV cache block을 더했다. scheduler와 model runner가 같은 block 수와 block 크기를 쓴다.
step04에서 기록에 빈 block 줄의 순서, 내보낸 block, prefix cache hit을 더 남겼다.
이 단계(step06)에서는 그 기록을 manager의 함수(`free_block_ids`, `evicted_block_ids`)로 읽는다.
manager가 vLLM식이든 SGLang식이든 같은 기록이 남는다. SGLang식이면 block은 page이고 빈 block 줄은 빈 page 줄이다.
"""

from __future__ import annotations

from dataclasses import dataclass

from mini_engine.config import EngineConfig, ModelConfig
from mini_engine.fake_model import FakeModel, NullModel
from mini_engine.model_runner import ModelRunner, ModelRunnerOutput
from mini_engine.request import Request
from mini_engine.scheduler import EngineCoreOutput, Scheduler, SchedulerOutput


@dataclass
class StepRecord:
    """step 하나에서 일어난 일. 노트북과 테스트가 이것으로 step을 들여다본다.

    Attributes:
        step: 1부터 센 step 번호.
        num_scheduled_tokens: 요청 이름 → 이번 step에 계산한 token 수.
        positions: 요청 이름 → (첫 위치, 끝 위치). 둘 다 포함한다.
        prompt_ids_sent: 요청 이름 → 이번 step에 scheduler가 model runner로 넘긴 prompt token id 수.
        hidden_shape: hidden states의 shape. (계산한 token 수의 합, 1024).
        logits_shape: logits의 shape. (sample한 요청 수, 151936).
        new_token_ids: 요청 이름 → 이번 step에 나온 token id 목록.
        kv_len: 요청 이름 → step이 끝난 뒤 KV cache에 적힌 위치 수(끝난 요청은 끝나기 직전 값).
        finished: 이번 step으로 끝난 요청 이름.
        preemptions: (block을 원한 요청, 선점된 요청) 쌍. 예: [("C", "D")].
        num_free_blocks: step이 끝난 뒤(끝난 요청의 block을 돌려받은 뒤) 빈 block 수.
        block_table: step이 끝난 뒤 요청 이름 → 들고 있는 block id.
        prefix_hits: 이번 step에 waiting에서 들어온 요청 이름 → prefix cache hit한 token 수.
        new_block_ids: 이번 step에 waiting에서 들어온 요청 이름 → 받은 block id 전부. hit한 block이 앞에 온다.
        evicted: 이번 step에 내보낸(hash를 지우고 다른 요청에게 준) block id. 일어난 순서대로.
        free_queue_scheduled: schedule 직후(끝난 요청의 block을 돌려받기 전) 빈 block 줄. 앞에서부터.
        free_queue: step이 끝난 뒤 빈 block 줄. 앞에서부터.
    """

    step: int
    num_scheduled_tokens: dict[str, int]
    positions: dict[str, tuple[int, int]]
    prompt_ids_sent: dict[str, int]
    hidden_shape: tuple[int, int]
    logits_shape: tuple[int, int]
    new_token_ids: dict[str, list[int]]
    kv_len: dict[str, int]
    finished: list[str]
    preemptions: list[tuple[str, str]]
    num_free_blocks: int
    block_table: dict[str, list[int]]
    prefix_hits: dict[str, int]
    new_block_ids: dict[str, list[int]]
    evicted: list[int]
    free_queue_scheduled: list[int]
    free_queue: list[int]


class EngineCore:
    """scheduler와 model runner를 묶어 step 루프를 도는 engine core.

    Args:
        engine_config: token budget, block 수와 크기, seed.
        model_config: 가짜 모델이 흉내 낼 모델 크기.

    불변식: step()을 한 번 부를 때마다 history에 StepRecord가 하나 붙는다(할 일이 없던 step은 빼고).

    예:
        >>> core = EngineCore(EngineConfig(max_num_batched_tokens=2048))
        >>> core.add_request(Request("req-0", [785, 6722, 315, 9625, 374], max_tokens=3))
        >>> [r.num_scheduled_tokens for r in core.run_until_done()]
        [{'req-0': 5}, {'req-0': 1}, {'req-0': 1}]
    """

    def __init__(
        self, engine_config: EngineConfig | None = None, model_config: ModelConfig | None = None
    ) -> None:
        self.engine_config = engine_config or EngineConfig()
        self.model_config = model_config or ModelConfig()
        cfg = self.engine_config
        self.scheduler = Scheduler(
            max_num_batched_tokens=cfg.max_num_batched_tokens,
            num_gpu_blocks=cfg.num_gpu_blocks,
            block_size=cfg.block_size,
            max_num_seqs=cfg.max_num_seqs,
            enable_chunked_prefill=cfg.enable_chunked_prefill,
            long_prefill_token_threshold=cfg.long_prefill_token_threshold,
            enable_prefix_caching=cfg.enable_prefix_caching,
            hash_algo=cfg.prefix_caching_hash_algo,
            prefix_cache=cfg.prefix_cache,
        )
        # 실제 규모 예제는 token 수만 세면 되므로 계산을 건너뛰는 모델을 쓴다.
        model = (
            FakeModel(self.model_config, seed=cfg.seed)
            if cfg.run_model
            else NullModel(self.model_config)
        )
        # model runner의 KV cache 배열은 scheduler가 나눠 주는 block id와 같은 칸을 가리켜야 한다.
        self.model_runner = ModelRunner(model, cfg.num_gpu_blocks, cfg.block_size)
        self.history: list[StepRecord] = []

    def add_request(self, request: Request) -> None:
        """요청을 scheduler의 waiting에 넣는다."""
        # 실제: EngineCore.add_request는 요청을 검사하고 scheduler.add_request를 부른다.
        # block hash 함수도 이때 붙는다(실제는 Request를 만들 때 넘긴다).
        if self.engine_config.enable_prefix_caching:
            self.scheduler.kv_cache_manager.attach_hasher(request)
        self.scheduler.add_request(request)

    def has_unfinished_requests(self) -> bool:
        """끝나지 않은 요청이 있으면 True."""
        return self.scheduler.has_unfinished_requests()

    def step(self) -> list[EngineCoreOutput]:
        """step 하나를 돌리고 요청마다의 출력을 돌려준다. 할 일이 없으면 빈 목록."""
        kv = self.scheduler.kv_cache_manager
        num_evicted_before = len(kv.evicted_block_ids)
        # 1) 이번 step에 요청마다 token 몇 개를 계산할지 정한다. block도 이때 꺼낸다.
        so = self.scheduler.schedule()
        queue_scheduled = kv.free_block_ids()
        if so.total_num_scheduled_tokens == 0:
            # 요청 모두가 선점되어 아무도 token을 받지 못한 step이다. 선점된 요청의 상태만 지운다.
            for req_id in so.preempted_req_ids:
                self.model_runner.remove_request(req_id)
            return []
        # 2) 정한 token들로 모델을 돌린다. KV cache가 이때 적힌다.
        self.model_runner.execute_model(so)
        # 3) prompt를 끝까지 계산한 요청마다 다음 token 하나를 고른다.
        mro = self.model_runner.sample_tokens()
        # 4) 고른 token을 요청에 붙이고 끝난 요청을 정리한다.
        outputs = self.scheduler.update_from_output(so, mro.sampled_token_ids)
        self._record(so, mro, outputs, queue_scheduled, kv.evicted_block_ids[num_evicted_before:])
        # 끝난 요청은 model runner에서도 지운다.
        # 실제: 다음 step의 SchedulerOutput.finished_req_ids로 model runner에 알린다.
        for out in outputs:
            if out.finished:
                self.model_runner.remove_request(out.request_id)
        return outputs

    def run_until_done(self) -> list[StepRecord]:
        """모든 요청이 끝날 때까지 step을 돌리고, 이번에 돈 step의 기록을 돌려준다.

        Raises:
            RuntimeError: 어떤 요청도 진행하지 못하는 step이 나오면. 요청 하나가 KV cache 전체보다 길 때다.
        """
        start = len(self.history)
        while self.has_unfinished_requests():
            before = (len(self.history), self.scheduler.stats.num_preemptions)
            self.step()
            # token을 받은 요청도, 선점도 없었다면 다음 step도 똑같다. block이 영영 모자란 것이므로 멈춘다.
            # 실제: 요청을 받을 때 max_model_len과 KV cache 크기로 미리 거른다.
            if (len(self.history), self.scheduler.stats.num_preemptions) == before:
                raise RuntimeError("KV cache가 모자라 어떤 요청도 진행하지 못한다")
        return self.history[start:]

    def _record(
        self,
        so: SchedulerOutput,
        mro: ModelRunnerOutput,
        outputs: list[EngineCoreOutput],
        queue_scheduled: list[int],
        evicted: list[int],
    ) -> None:
        """step 하나의 기록을 history에 붙인다."""
        kv = self.scheduler.kv_cache_manager
        new_prompt = {n.request_id: len(n.prompt_token_ids) for n in so.scheduled_new_reqs}
        positions: dict[str, tuple[int, int]] = {}
        row = 0
        # 입력 행은 num_scheduled_tokens의 순서대로 이어져 있다. 요청마다 자기 구간을 잘라 본다.
        for req_id, n in so.num_scheduled_tokens.items():
            positions[req_id] = (int(mro.positions[row]), int(mro.positions[row + n - 1]))
            row += n
        self.history.append(
            StepRecord(
                step=len(self.history) + 1,
                num_scheduled_tokens=dict(so.num_scheduled_tokens),
                positions=positions,
                # 처음 보는 요청만 prompt token id를 싣고, 나머지는 0개다.
                prompt_ids_sent={r: new_prompt.get(r, 0) for r in so.num_scheduled_tokens},
                hidden_shape=mro.hidden_shape,
                logits_shape=mro.logits_shape,
                new_token_ids={o.request_id: list(o.new_token_ids) for o in outputs},
                kv_len={r: self.model_runner.kv_len(r) for r in so.num_scheduled_tokens},
                finished=[o.request_id for o in outputs if o.finished],
                preemptions=list(so.preemptions),
                num_free_blocks=kv.num_free_blocks,
                block_table={r: kv.get_block_ids(r) for r in kv.req_to_blocks},
                prefix_hits=dict(so.prefix_hits),
                new_block_ids={n.request_id: list(n.block_ids) for n in so.scheduled_new_reqs},
                evicted=list(evicted),
                free_queue_scheduled=queue_scheduled,
                free_queue=kv.free_block_ids(),
            )
        )
