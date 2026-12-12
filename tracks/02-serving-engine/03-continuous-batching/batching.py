"""static batching, continuous batching, Triton dynamic batching을 step 단위 모형으로 비교한다.

세 방식의 차이는 "batch를 언제 다시 짜느냐"다.
- static batching: batch 하나를 짜면 그 안의 요청이 모두 끝날 때까지 새 요청을 받지 않는다.
- continuous batching(iteration-level scheduling): step마다 batch를 다시 짠다. 끝난 요청의 자리에
  기다리던 요청이 바로 들어온다. vLLM의 Scheduler가 이렇게 한다.
- dynamic batching(Triton): 요청 단위 실행이다. 모인 요청을 한 번에 실행하고, 더 모으려고
  max_queue_delay만큼 기다릴 수 있다.

step 모형의 규칙(vLLM v0.34.0 `Scheduler.schedule()`을 줄인 것)
1. 이미 도는 요청(running)부터 넣는다. decode 중이면 1 token, prompt가 남았으면 남은 만큼.
2. 남은 token budget(max_num_batched_tokens)과 자리(max_num_seqs)가 있으면 기다리는 요청을
   도착 순서대로 넣는다. budget보다 긴 prompt는 남은 budget만큼 잘라 넣는다(chunked prefill).
3. prompt를 다 계산한 step에 첫 token이 나오고, 그 뒤 step마다 token이 하나씩 나온다.
   요청 하나는 prompt + 생성 - 1개의 token을 계산하면 끝난다(마지막 token은 계산할 필요가 없다).

짝이 되는 실제 코드와 출처
- vLLM Scheduler.schedule(): vllm/v1/core/sched/scheduler.py
  https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/scheduler.py
- Yu 외, "Orca: A Distributed Serving System for Transformer-Based Generative Models"(OSDI 2022)
- Triton dynamic batcher: https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html

실제와 다르게 줄인 것
- 실제: KV cache block이 모자라면 요청을 preemption한다. 여기서는 block이 넉넉하다고 본다.
- 실제: running 요청은 도착 순서가 아니라 스케줄러의 정책(FCFS, priority) 순서다. 여기서는 FCFS 하나다.
- 실제: Triton은 preferred_batch_size, 요청별 timeout 같은 설정이 더 있다. 여기서는 두 손잡이만 둔다.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Req:
    """요청 하나.

    Attributes:
        name: 이름(A, B, ...).
        arrival: 도착 step(1부터).
        prompt: prompt token 수.
        output: 생성할 token 수.
    """

    name: str
    arrival: int
    prompt: int
    output: int

    @property
    def total_compute(self) -> int:
        """끝날 때까지 계산할 token 수 = prompt + output - 1."""
        return self.prompt + self.output - 1


# 글의 요청 4개. 출처: 「batch를 step마다 다시 짜면 누가 덜 기다릴까?」의 표.
PAPER_REQS = [Req("A", 1, 6, 6), Req("B", 1, 3, 2), Req("C", 2, 6, 4), Req("D", 3, 4, 3)]


@dataclass
class Step:
    """step 하나의 기록. scheduled는 요청별로 이번에 계산한 token 수다."""

    step: int
    scheduled: dict[str, int]
    sampled: list[str]
    finished: list[str]
    waiting: list[str]


@dataclass
class Result:
    """한 번 돌린 결과.

    Attributes:
        steps: step 기록.
        first_token: 요청별 첫 token이 나온 step.
        finish: 요청별 끝난 step.
    """

    steps: list[Step] = field(default_factory=list)
    first_token: dict[str, int] = field(default_factory=dict)
    finish: dict[str, int] = field(default_factory=dict)

    def wait_sum(self, reqs: list[Req]) -> int:
        """요청마다 (첫 token step - 도착 step)의 합. 첫 token을 받기까지 더 기다린 step 수."""
        return sum(self.first_token[r.name] - r.arrival for r in reqs)

    def requests_per_step(self) -> float:
        """step 하나에 함께 돈 요청 수의 평균. GPU 한 번 실행이 몇 요청의 일을 했나."""
        return sum(len(s.scheduled) for s in self.steps) / len(self.steps)


def _plan_step(running, waiting, done, reqs, max_num_seqs, budget):
    """이번 step에 요청별로 계산할 token 수를 정한다(running 먼저, 그다음 waiting을 도착 순서로)."""
    plan: dict[str, int] = {}
    # 1. 이미 도는 요청: prompt가 남았으면 남은 만큼, 아니면 decode 1 token. budget을 넘지 않게 자른다.
    for name in running:
        if budget == 0:
            break
        left = reqs[name].prompt - done[name]
        n = min(left if left > 0 else 1, budget)
        plan[name] = n
        budget -= n
    # 2. 기다리는 요청: 자리와 budget이 남아 있는 동안 도착 순서대로 넣는다. 긴 prompt는 잘라 넣는다.
    admitted = []
    for name in waiting:
        if budget == 0 or len(running) + len(admitted) >= max_num_seqs:
            break
        n = min(reqs[name].prompt, budget)
        plan[name] = n
        budget -= n
        admitted.append(name)
    return plan, admitted


def _apply(plan, done, reqs, step, result) -> tuple[list[str], list[str]]:
    """계산한 token을 더하고, 첫 token이 나온 요청과 끝난 요청을 고른다."""
    sampled, finished = [], []
    for name, n in plan.items():
        done[name] += n
        # prompt를 다 계산한 step부터 token이 나온다(prompt 중간 조각의 step에는 나오지 않는다).
        if done[name] >= reqs[name].prompt:
            sampled.append(name)
            result.first_token.setdefault(name, step)
        if done[name] == reqs[name].total_compute:
            finished.append(name)
            result.finish[name] = step
    return sampled, finished


def run_continuous(reqs: list[Req], max_num_seqs: int, budget: int) -> Result:
    """continuous batching: step마다 batch를 다시 짠다.

    Args:
        reqs: 요청 목록. 도착 순서로 정렬해 쓰고, 도착이 같으면 목록 순서를 따른다.
        max_num_seqs: 한 step에 함께 도는 요청 수의 상한.
        budget: 한 step에 계산할 token 수의 상한(max_num_batched_tokens).

    Returns:
        Result. 예) 글의 A~D, (3, 8) -> 6 step, 첫 token A 1, B 2, C 2, D 4
    """
    reqs = sorted(
        reqs, key=lambda r: r.arrival
    )  # waiting은 FCFS다. 정렬은 안정적이라 동률은 목록 순서
    by_name = {r.name: r for r in reqs}
    done = {r.name: 0 for r in reqs}
    running: list[str] = []
    result, step = Result(), 0
    while len(result.finish) < len(reqs):
        step += 1
        waiting = [
            r.name
            for r in reqs
            if r.arrival <= step and r.name not in running and r.name not in result.finish
        ]
        plan, admitted = _plan_step(running, waiting, done, by_name, max_num_seqs, budget)
        running += admitted
        sampled, finished = _apply(plan, done, by_name, step, result)
        running = [n for n in running if n not in finished]
        left = [n for n in waiting if n not in admitted]
        result.steps.append(Step(step, plan, sampled, finished, left))
    return result


def run_static(reqs: list[Req], max_num_seqs: int, budget: int) -> Result:
    """static batching: 짠 batch가 모두 끝나야 다음 batch를 짠다.

    batch를 짤 때 이미 도착한 요청을 max_num_seqs개까지 넣는다. batch 안의 step은 continuous와 같은
    규칙(running 먼저, budget 안에서 prompt를 잘라 넣음)으로 돈다. 다른 점은 batch가 도는 동안
    새 요청을 받지 않는다는 것 하나다.

    예) 글의 A~D, (3, 8) -> 10 step, 첫 token A 1, B 2, C 7, D 8
    """
    reqs = sorted(
        reqs, key=lambda r: r.arrival
    )  # waiting은 FCFS다. 정렬은 안정적이라 동률은 목록 순서
    by_name = {r.name: r for r in reqs}
    done = {r.name: 0 for r in reqs}
    result, step = Result(), 0
    batch: list[str] = []
    while len(result.finish) < len(reqs):
        step += 1
        if not batch:
            # 앞 batch가 다 끝났다: 도착한 요청으로 새 batch를 짠다.
            batch = [r.name for r in reqs if r.arrival <= step and r.name not in result.finish][
                :max_num_seqs
            ]
        # batch 안의 요청은 모두 running으로 보고(새로 넣을 waiting은 없다) token을 나눈다.
        plan, _ = _plan_step(batch, [], done, by_name, max_num_seqs, budget)
        sampled, finished = _apply(plan, done, by_name, step, result)
        batch = [n for n in batch if n not in finished]
        waiting = [
            r.name
            for r in reqs
            if r.arrival <= step and r.name not in result.finish and r.name not in plan
        ]
        result.steps.append(Step(step, plan, sampled, finished, waiting))
    return result


# ---------------------------------------------------------------- Triton dynamic batching


@dataclass(frozen=True)
class Batch:
    """dynamic batcher가 한 번 실행한 batch. 시간 단위는 ms."""

    members: tuple[int, ...]
    start: float
    end: float


def linear_exec_ms(fixed: float = 4.0, per_request: float = 1.0) -> Callable[[int], float]:
    """batch 크기 n의 실행 시간 = fixed + per_request × n(ms). 글의 가정: 4 + 1·n."""
    return lambda n: fixed + per_request * n


def dynamic_batching(
    arrivals: list[float],
    max_batch_size: int,
    max_queue_delay: float,
    exec_ms: Callable[[int], float],
) -> list[Batch]:
    """Triton dynamic batcher의 규칙으로 요청을 묶어 실행한다.

    Args:
        arrivals: 요청별 도착 시각(ms, 오름차순).
        max_batch_size: batch 하나의 최대 요청 수. 1이면 batching을 하지 않는다.
        max_queue_delay: 가장 오래 기다린 요청이 이만큼(ms) 기다리면 모인 만큼으로 실행한다.
        exec_ms: batch 크기 -> 실행 시간(ms).

    Returns:
        Batch 목록(실행 순서).

    batch를 닫는 때 = max(GPU가 비는 때, min(맨 앞 요청 도착 + delay, max_batch_size번째 요청 도착)).
    닫는 때까지 도착한 요청을 max_batch_size개까지 넣는다.
    """
    batches: list[Batch] = []
    gpu_free, i = 0.0, 0
    while i < len(arrivals):
        deadline = arrivals[i] + max_queue_delay
        # batch가 꽉 차는 시각: max_batch_size번째 요청이 도착하는 때. 그만큼 요청이 없으면 오지 않는다.
        last = i + max_batch_size - 1
        full_at = arrivals[last] if last < len(arrivals) else math.inf
        close = max(gpu_free, arrivals[i], min(deadline, full_at))
        members = tuple(k for k in range(i, len(arrivals)) if arrivals[k] <= close)[:max_batch_size]
        end = close + exec_ms(len(members))
        batches.append(Batch(members, close, end))
        gpu_free, i = end, i + len(members)
    return batches


def latencies(arrivals: list[float], batches: list[Batch]) -> list[float]:
    """요청별 latency(ms) = 그 요청이 든 batch가 끝난 시각 - 도착 시각."""
    out = [0.0] * len(arrivals)
    for b in batches:
        for k in b.members:
            out[k] = b.end - arrivals[k]
    return out
