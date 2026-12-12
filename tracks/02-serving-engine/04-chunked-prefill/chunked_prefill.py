"""chunked prefill: 긴 prompt를 token budget에 맞춰 잘라 decode 사이에 끼워 넣는다.

step마다 계산할 token 수의 상한(token budget, vLLM의 `--max-num-batched-tokens`)을 두고,
decode 중인 요청을 먼저 넣은 뒤 남은 budget에 들어가는 만큼만 prompt를 넣는다.
그러면 한 step의 크기가 budget을 넘지 않아 decode의 token 간격이 고르게 되고,
대가로 긴 prompt의 첫 token(TTFT)이 늦어진다.

짝이 되는 실제 코드와 출처
- vLLM v0.34.0 `Scheduler.schedule()`: RUNNING 루프와 WAITING 루프가 모두
  `num_new_tokens = min(num_new_tokens, token_budget)` 한 줄로 prompt를 자른다.
  https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/scheduler.py
- Agrawal 외, "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve"(OSDI 2024),
  chunked-prefills와 stall-free batching. 4.3절: 조각으로 나누면 앞 조각의 KV를 다시 읽는다.
  https://arxiv.org/abs/2403.02310
- vLLM 문서 docs/configuration/optimization.md: 작은 budget은 ITL에, 큰 budget은 TTFT에 좋다.

실제와 다르게 줄인 것
- 실제: `long_prefill_token_threshold`로 한 요청이 한 step에 받을 prompt 조각을 더 줄일 수 있다.
  여기서는 다루지 않는다.
- 실제: KV cache block이 모자라면 preemption이 일어난다. 여기서는 block이 넉넉하다고 본다.
- 실제: step 시간은 kernel, batch 모양, CUDA graph에 따라 달라진다. 최대 ITL 모형은 step 시간을
  "고정 시간 + prompt token당 시간"의 직선으로 둔다. 실제 GPU 기록에서는 같은 크기의 조각이라도
  뒤 조각일수록 앞 조각의 KV를 더 읽어 step이 길어진다(노트북 Step 6).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Req:
    """요청 하나. arrival은 도착 step(1부터), prompt와 output은 token 수다."""

    name: str
    arrival: int
    prompt: int
    output: int

    @property
    def total_compute(self) -> int:
        """끝날 때까지 계산할 token 수 = prompt + output - 1(마지막 token은 계산하지 않는다)."""
        return self.prompt + self.output - 1


# 글의 요청 4개. 출처: 「긴 prompt를 잘라 넣으면 decode는 무엇을 얻을까?」의 첫 표.
# A, B는 짧은 prompt로 먼저 decode를 시작하고, C는 prompt 20 token짜리 긴 요청이다.
POST_REQS = [Req("A", 1, 3, 8), Req("B", 1, 3, 8), Req("C", 2, 20, 3), Req("D", 3, 4, 3)]
# 글의 모형 설정: 한 step에 함께 도는 요청 수의 상한.
POST_MAX_NUM_SEQS = 4


@dataclass
class Step:
    """step 하나의 기록. scheduled는 요청별로 이번 step에 계산한 token 수다."""

    step: int
    scheduled: dict[str, int]
    sampled: list[str]
    finished: list[str]
    waiting: list[str]

    @property
    def total(self) -> int:
        """이 step에 계산한 token 수의 합. budget을 넘지 않는다."""
        return sum(self.scheduled.values())


@dataclass
class Run:
    """한 번 돌린 결과. first_token과 finish는 요청별 step 번호다. prompts는 요청별 prompt 길이다."""

    budget: int
    prompts: dict[str, int]
    steps: list[Step] = field(default_factory=list)
    first_token: dict[str, int] = field(default_factory=dict)
    finish: dict[str, int] = field(default_factory=dict)

    def chunks(self, name: str) -> list[int]:
        """요청 name의 prompt가 나뉜 조각(token 수) 목록. 예) budget 8의 C -> [6, 6, 6, 2]"""
        out, done = [], 0
        prompt = self.prompts[name]
        for s in self.steps:
            n = s.scheduled.get(name, 0)
            if n and done < prompt:
                out.append(n)
                done += n
        return out

    def max_step_tokens(self) -> int:
        """한 step에 계산한 token 수의 최대."""
        return max(s.total for s in self.steps)

    def total_tokens(self) -> int:
        """모든 step에서 계산한 token 수의 합. budget을 바꿔도 같다."""
        return sum(s.total for s in self.steps)

    def tokens_until_first(self, name: str) -> int:
        """요청 name이 첫 token을 받는 step까지 batch 전체가 계산한 token 수."""
        return sum(s.total for s in self.steps if s.step <= self.first_token[name])


def _take(want: int, budget_left: int, chunked: bool) -> int:
    """요청이 원하는 token 수 want 중 이번 step에 줄 수를 정한다(vLLM의 min 한 줄)."""
    if not chunked and want > budget_left:
        # 실제: chunked prefill을 끄면 prompt가 다 들어가지 않는 요청은 이번 step에 받지 않는다.
        return 0
    return min(want, budget_left)


def _plan(running, waiting, done, reqs, max_num_seqs, budget, chunked):
    """이번 step의 요청별 token 수. RUNNING 먼저, 남은 budget으로 WAITING을 도착 순서대로 받는다."""
    plan: dict[str, int] = {}
    for name in running:
        left = reqs[name].prompt - done[name]
        # prompt가 남았으면 남은 만큼을, 아니면 decode 1 token을 원한다.
        n = _take(left if left > 0 else 1, budget, chunked=True)
        if n:
            plan[name] = n
            budget -= n
    admitted = []
    for name in waiting:
        if len(running) + len(admitted) >= max_num_seqs:
            break
        n = _take(reqs[name].prompt, budget, chunked)
        if n == 0:
            # FCFS: 앞 요청이 못 들어가면 뒤 요청도 기다린다.
            break
        plan[name] = n
        budget -= n
        admitted.append(name)
    return plan, admitted


def simulate(
    reqs: list[Req], budget: int, max_num_seqs: int = POST_MAX_NUM_SEQS, chunked: bool = True
) -> Run:
    """요청 목록을 token budget 하나로 step마다 스케줄한다.

    Args:
        reqs: 요청 목록. 도착 순서로 정렬해 쓰고, 도착이 같으면 목록 순서를 따른다.
        budget: 한 step에 계산할 token 수의 상한(max_num_batched_tokens).
        max_num_seqs: 한 step에 함께 도는 요청 수의 상한.
        chunked: False면 prompt를 자르지 않는다(prompt가 남은 budget보다 크면 다음 step으로).

    Returns:
        Run. 불변식: 모든 step에서 total <= budget, total_tokens()는 sum(total_compute)와 같다.

    예) simulate(POST_REQS, 8).chunks("C") -> [6, 6, 6, 2], first_token["C"] -> 5
    """
    reqs = sorted(
        reqs, key=lambda r: r.arrival
    )  # waiting은 FCFS다. 정렬은 안정적이라 동률은 목록 순서
    if not chunked and any(r.prompt > budget for r in reqs):
        # 자르지 않으면 budget보다 긴 prompt는 영영 들어가지 못해 모형이 끝나지 않는다.
        raise ValueError(f"chunked prefill 없이 budget {budget}보다 긴 prompt는 넣을 수 없다")
    by_name = {r.name: r for r in reqs}
    done = {r.name: 0 for r in reqs}
    run = Run(budget, {r.name: r.prompt for r in reqs})
    running: list[str] = []
    step = 0
    while len(run.finish) < len(reqs):
        step += 1
        waiting = [
            r.name
            for r in reqs
            if r.arrival <= step and r.name not in running and r.name not in run.finish
        ]
        plan, admitted = _plan(running, waiting, done, by_name, max_num_seqs, budget, chunked)
        running += admitted
        sampled, finished = _account(plan, done, by_name, step, run)
        running = [n for n in running if n not in finished]
        run.steps.append(
            Step(step, plan, sampled, finished, [n for n in waiting if n not in admitted])
        )
    return run


def _account(plan, done, reqs, step, run) -> tuple[list[str], list[str]]:
    """계산한 token을 더하고 첫 token이 나온 요청과 끝난 요청을 고른다."""
    sampled, finished = [], []
    for name, n in plan.items():
        done[name] += n
        # prompt 조각의 중간 step에서는 token이 나오지 않는다. prompt를 다 계산한 step부터 나온다.
        if done[name] >= reqs[name].prompt:
            sampled.append(name)
            run.first_token.setdefault(name, step)
        if done[name] == reqs[name].total_compute:
            finished.append(name)
            run.finish[name] = step
    return sampled, finished


def prefill_steps(prompt: int, budget: int, decodes: int) -> int:
    """decode 요청 decodes개가 budget에서 1씩 먼저 받을 때 prompt가 나뉘는 step 수 = ceil(L / (B - n)).

    예) prefill_steps(20, 8, 2) -> 4
    """
    room = budget - decodes
    if room <= 0:
        raise ValueError(f"budget {budget}이 decode {decodes}개를 넣고 남는 자리가 없다")
    return math.ceil(prompt / room)


@dataclass(frozen=True)
class ChunkWork:
    """prompt 조각 하나의 Attention 일(layer 하나, head 하나 기준).

    Attributes:
        new_query: 이번 step에 새로 계산하는 token 수(Query).
        reread_kv: 앞 조각이 KV cache에 올려 둔 것을 다시 읽는 token 수.
        qk_pairs: causal Attention의 Query-Key 쌍 수.
    """

    new_query: int
    reread_kv: int
    qk_pairs: int


def attention_work(chunks: list[int]) -> list[ChunkWork]:
    """prompt를 chunks로 나눠 계산할 때 조각별 Attention의 일을 센다.

    causal Attention에서 j번째 token(1부터)은 자기를 포함해 앞의 j개를 본다.
    앞에 이미 p개가 계산된 조각 c개의 쌍 수 = sum(p+1 .. p+c) = c·p + c(c+1)/2.

    불변식: 쌍 수의 합은 나누는 방법과 상관없이 L(L+1)/2다.
    예) attention_work([6, 6, 6, 2]) -> 쌍 21, 57, 93, 39(합 210), 다시 읽는 KV 0, 6, 12, 18(합 36)
    """
    out, prev = [], 0
    for c in chunks:
        out.append(ChunkWork(c, prev, c * prev + c * (c + 1) // 2))
        prev += c
    return out


# ---------------------------------------------------------------- 가장 긴 ITL 모형
# 출처: 「P/D 분리는 처리량을 늘리지 않는다: 그럼 언제 쓸까?」의 가정.
# decode step 하나 20 ms, prompt token 1,000개의 prefill 50 ms(= token당 0.05 ms).
DECODE_STEP_MS = 20.0
PREFILL_MS_PER_TOKEN = 0.05


def step_ms(
    prefill_tokens: int, decode_ms: float = DECODE_STEP_MS, per_token: float = PREFILL_MS_PER_TOKEN
) -> float:
    """prefill token이 prefill_tokens개 든 step의 시간(ms) = decode_ms + per_token × prefill_tokens."""
    return decode_ms + per_token * prefill_tokens


def max_itl_ms(prompt: int, chunk: int | None = None) -> float:
    """decode 중인 요청이 다른 요청의 prompt를 만났을 때 겪는 가장 긴 token 간격(ms).

    Args:
        prompt: 끼어드는 요청의 prompt token 수.
        chunk: chunked prefill의 조각 크기. None이면 prompt를 한 step에 통째로 넣는다.

    Returns:
        가장 무거운 step의 시간. 예) max_itl_ms(4000) -> 220.0, max_itl_ms(4000, 512) -> 45.6
    """
    biggest = prompt if chunk is None else min(prompt, chunk)
    return step_ms(biggest)


# ---------------------------------------------------------------- GPU 기록 읽기
# 출처: ../gpu/client.py의 interference. decode 요청 하나(출력 600 token)가 도는 동안
# 0.5초 간격으로 7,680 token prompt를 하나씩 넣고, decode 쪽 stream이 도착한 시각을 남긴다.
# token 간격이 이 값보다 길면 그 step에 prompt 조각이 끼었다고 본다. 기록의 decode만 도는 step은
# 2.5 ms 안팎이고, prompt 조각이 든 step은 11 ms 이상이라 그 사이의 값을 고른다.
STALL_MS = 10.0


def token_gaps_ms(times_ms: list[float]) -> list[float]:
    """stream으로 받은 token 시각(ms) 목록을 이웃한 두 token의 간격(ITL, ms) 목록으로 바꾼다.

    Args:
        times_ms: 같은 시계로 잰 도착 시각, 오름차순. 길이 n.

    Returns:
        길이 n - 1의 간격. 예) token_gaps_ms([0, 2.5, 5, 30]) -> [2.5, 2.5, 25.0]
    """
    return [b - a for a, b in zip(times_ms, times_ms[1:], strict=False)]


def stalls(gaps_ms: list[float], threshold_ms: float = STALL_MS) -> list[tuple[int, float]]:
    """threshold_ms보다 긴 간격의 (위치, 간격 ms) 목록. 다른 요청의 prompt가 끼어든 step이다.

    예) stalls([2.5, 25.0, 2.5]) -> [(1, 25.0)]
    """
    return [(i, g) for i, g in enumerate(gaps_ms) if g > threshold_ms]
