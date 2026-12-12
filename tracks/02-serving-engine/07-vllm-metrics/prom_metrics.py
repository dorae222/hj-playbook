"""benchmark 지표 읽기: token 도착 시각에서 TTFT·ITL·TPOT·E2EL, 집계, goodput, Prometheus histogram.

이 파일은 네 부분이다.
1. KV block이 모자라면 preemption을 하는 작은 스케줄러. 요청 4개의 token이 어느 step에 나오는지 정한다.
2. client 쪽 지표: `vllm bench serve`가 chunk 도착 시각으로 계산하는 규칙과 집계, goodput.
3. server 쪽 지표: `/metrics`의 Prometheus text를 읽고, histogram 두 장의 차이로 이번 부하의 분포와
   `histogram_quantile()`을 구한다.
4. GPU 기록 읽기: 실제 vLLM에 건 부하의 client jsonl과 /metrics 두 장을 같은 표에 놓는다.

짝이 되는 실제 코드(vLLM v0.34.0)
- client 계산과 집계: `vllm/benchmarks/serve.py`의 calculate_metrics()(goodput 689~692행),
  `vllm/benchmarks/lib/endpoint_request_func.py`(chunk마다 시각을 찍는다)
- server 이벤트 구간: `vllm/v1/metrics/stats.py`(QUEUED, SCHEDULED, NEW_TOKENS)
- histogram 기본 경계: `vllm/v1/metrics/buckets.py`
- 스케줄러와 preemption: `vllm/v1/core/sched/scheduler.py` schedule()
  https://github.com/vllm-project/vllm/tree/v0.34.0
- Prometheus `histogram_quantile()`: prometheus/docs/querying/functions.md(bucket 안 선형 보간)

실제와 다르게 줄인 것
- 실제: step 길이는 batch 크기와 token 수에 따라 바뀐다. 여기서는 STEP_MS = 20 ms로 고정한 모형이다.
- 실제: block 할당은 prefix caching, 사전 할당(lookahead), 우선순위를 함께 본다. 여기서는 FCFS와
  "필요한 block = ceil(계산할 token 수 / block 크기)"만 쓴다.
- 실제: Prometheus text에는 HELP, TYPE, timestamp, escape된 label 값이 있다. 여기서는 sample 줄만 읽는다.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field, fields

import numpy as np

STEP_MS = 20.0  # 모형의 step 하나 길이. 글의 가정이고 잰 값이 아니다

# ---------------------------------------------------------------- 1. block이 모자라면 preemption


@dataclass(frozen=True)
class Req:
    """요청 하나. arrive는 도착 step(1부터), prompt와 output은 token 수."""

    name: str
    arrive: int
    prompt: int
    output: int


# 출처: 「preemption 한 번은 benchmark 결과의 어디에 남을까?」의 요청 표.
POST_REQS = (Req("A", 1, 6, 6), Req("B", 1, 3, 2), Req("C", 2, 6, 4), Req("D", 3, 4, 3))
POST_MAX_NUM_SEQS = 3
POST_BUDGET = 8  # max_num_batched_tokens
POST_BLOCK_SIZE = 4  # block 하나에 token 4개


@dataclass
class _State:
    """스케줄러 안에서 바뀌는 요청 상태."""

    req: Req
    computed: int = 0  # KV에 들어간 token 수
    generated: int = 0  # 만든 출력 token 수
    blocks: int = 0  # 쥐고 있는 block 수

    @property
    def num_tokens(self) -> int:
        """prompt + 지금까지 만든 token. 다음에 계산할 대상의 끝이다."""
        return self.req.prompt + self.generated


@dataclass
class Trace:
    """스케줄러 결과. step 번호는 1부터 센다.

    Attributes:
        token_steps: 요청별로 token이 나온 step 목록.
        scheduled_steps: 요청별로 waiting에서 running으로 들어간 step 목록(preemption이 있으면 둘 이상).
        preemptions: (step, [밀려난 요청 이름]) 목록.
        last_step: 마지막 요청이 끝난 step.
    """

    token_steps: dict[str, list[int]] = field(default_factory=dict)
    scheduled_steps: dict[str, list[int]] = field(default_factory=dict)
    preemptions: list[tuple[int, list[str]]] = field(default_factory=list)
    last_step: int = 0


def _blocks_for(tokens: int, block_size: int) -> int:
    return math.ceil(tokens / block_size)


def _schedule_running(running, plan, budget, free, block_size, preempted) -> tuple[int, int]:
    """running을 앞에서부터 계속 돌린다. block이 모자라면 맨 뒤 요청을 밀어낸다(FCFS의 가장 낮은 우선순위)."""
    i = 0
    while i < len(running) and budget > 0:
        st = running[i]
        want = min(st.num_tokens - st.computed, budget)
        need = _blocks_for(st.computed + want, block_size) - st.blocks
        while need > free and running:
            victim = running.pop()  # 실제: scheduler.py는 self.running.pop()으로 밀어낸다
            free += victim.blocks
            victim.blocks, victim.computed = 0, 0  # block을 돌려주고 처음부터 다시 계산한다
            preempted.append(victim)
            if victim is st:
                break
        if any(p is st for p in preempted):
            break
        st.blocks += need
        free -= need
        plan[st.req.name] = want
        budget -= want
        i += 1
    return budget, free


def _schedule_waiting(waiting, running, plan, budget, free, block_size, max_num_seqs) -> int:
    """waiting 맨 앞부터 넣는다. 자리, budget, block 가운데 하나라도 모자라면 멈춘다(FCFS)."""
    while waiting and len(running) < max_num_seqs and budget > 0:
        st = waiting[0]
        want = min(st.num_tokens - st.computed, budget)
        need = _blocks_for(st.computed + want, block_size) - st.blocks
        if need > free:
            break
        waiting.pop(0)
        st.blocks += need
        free -= need
        running.append(st)
        plan[st.req.name] = want
        budget -= want
    return free


def simulate(
    reqs: Iterable[Req],
    num_blocks: int,
    max_num_seqs: int = POST_MAX_NUM_SEQS,
    budget: int = POST_BUDGET,
    block_size: int = POST_BLOCK_SIZE,
) -> Trace:
    """step마다 running을 먼저, 남은 budget으로 waiting을 넣는다. block이 모자라면 preemption.

    Args:
        reqs: 요청들. 도착 step 순서로 waiting에 들어간다.
        num_blocks: KV block 전체 수.
        max_num_seqs: 한 step에 돌 수 있는 요청 수.
        budget: 한 step에 계산할 token 수 상한(max_num_batched_tokens).
        block_size: block 하나에 담는 token 수.

    Returns:
        Trace. 예) simulate(POST_REQS, 6).preemptions -> [(5, ['D'])]
    """
    pending = sorted((_State(r) for r in reqs), key=lambda s: s.req.arrive)
    waiting: list[_State] = []
    running: list[_State] = []
    trace = Trace({s.req.name: [] for s in pending}, {s.req.name: [] for s in pending})
    free, step = num_blocks, 0
    while pending or waiting or running:
        step += 1
        while pending and pending[0].req.arrive <= step:
            waiting.append(pending.pop(0))
        plan: dict[str, int] = {}
        preempted: list[_State] = []
        left, free = _schedule_running(running, plan, budget, free, block_size, preempted)
        if preempted:
            trace.preemptions.append((step, [p.req.name for p in preempted]))
            waiting[:0] = list(reversed(preempted))  # 밀려난 요청은 waiting 맨 앞으로 간다
        else:  # 실제: 이 step에 preemption이 있었으면 새 요청을 받지 않는다
            before = {s.req.name for s in running}
            free = _schedule_waiting(waiting, running, plan, left, free, block_size, max_num_seqs)
            for s in running:
                if s.req.name not in before:
                    trace.scheduled_steps[s.req.name].append(step)
        free = _advance(running, plan, trace, step, free)
    trace.last_step = step
    return trace


def _advance(
    running: list[_State], plan: dict[str, int], trace: Trace, step: int, free: int
) -> int:
    """계획한 만큼 계산하고, 끝까지 계산한 요청은 token 하나를 만든다. 다 만든 요청은 block을 돌려준다."""
    for st in list(running):
        st.computed += plan.get(st.req.name, 0)
        if st.computed < st.num_tokens:
            continue  # prompt를 아직 덜 계산했다(chunked prefill)
        st.generated += 1
        trace.token_steps[st.req.name].append(step)
        if st.generated == st.req.output:
            running.remove(st)
            free += st.blocks
    return free


# ---------------------------------------------------------------- 2. client 쪽 지표


@dataclass(frozen=True)
class ClientTiming:
    """요청 하나를 client가 본 모습. 시각은 benchmark 시작 기준 ms.

    Attributes:
        name: 요청 이름.
        sent_ms: 보낸 시각.
        chunk_ms: streaming chunk가 도착한 시각들(오름차순).
        chunk_tokens: chunk마다 실린 token 수. None이면 모두 1.
    """

    name: str
    sent_ms: float
    chunk_ms: tuple[float, ...]
    chunk_tokens: tuple[int, ...] | None = None

    @property
    def output_tokens(self) -> int:
        return sum(self.chunk_tokens) if self.chunk_tokens else len(self.chunk_ms)

    @property
    def ttft(self) -> float:
        """보낸 때부터 첫 chunk까지."""
        return self.chunk_ms[0] - self.sent_ms

    @property
    def e2el(self) -> float:
        """보낸 때부터 마지막 chunk까지."""
        return self.chunk_ms[-1] - self.sent_ms

    @property
    def itl(self) -> list[float]:
        """이어진 두 chunk의 간격. 한 chunk 안의 token 사이 간격은 더하지 않는다."""
        return [b - a for a, b in zip(self.chunk_ms, self.chunk_ms[1:], strict=False)]

    @property
    def tpot(self) -> float:
        """(E2EL - TTFT) / (출력 token 수 - 1). token이 하나 이하면 0(serve.py와 같다)."""
        n = self.output_tokens
        return (self.e2el - self.ttft) / (n - 1) if n > 1 else 0.0


def client_timings(
    reqs: Iterable[Req], trace: Trace, step_ms: float = STEP_MS
) -> list[ClientTiming]:
    """도착 step k의 요청은 (k-1) × step_ms에 보내고, step s의 token은 s × step_ms에 닿는다고 놓는다."""
    out = []
    for r in reqs:
        times = tuple(s * step_ms for s in trace.token_steps[r.name])
        out.append(ClientTiming(r.name, (r.arrive - 1) * step_ms, times))
    return out


@dataclass(frozen=True)
class Agg:
    """지표 하나를 모은 값."""

    n: int
    mean: float
    median: float
    p99: float


def aggregate(samples: list[float], pct: float = 99.0) -> Agg:
    """평균, 중앙값, percentile. np.percentile의 기본(선형 보간)은 serve.py와 같다."""
    a = np.asarray(samples, dtype=float)
    return Agg(len(a), float(a.mean()), float(np.median(a)), float(np.percentile(a, pct)))


def summarize(timings: list[ClientTiming]) -> dict[str, Agg]:
    """TTFT, TPOT, E2EL은 요청마다 표본 하나, ITL은 모든 간격을 한 목록에 모은다."""
    itl = [x for t in timings for x in t.itl]
    return {
        "TTFT": aggregate([t.ttft for t in timings]),
        "TPOT": aggregate([t.tpot for t in timings]),
        "ITL": aggregate(itl),
        "E2EL": aggregate([t.e2el for t in timings]),
    }


def duration_ms(timings: list[ClientTiming]) -> float:
    """benchmark 시간 = 마지막 chunk - 처음 보낸 시각."""
    return max(t.chunk_ms[-1] for t in timings) - min(t.sent_ms for t in timings)


def throughput(timings: list[ClientTiming]) -> tuple[float, float]:
    """(request throughput req/s, output token throughput tok/s)."""
    sec = duration_ms(timings) / 1e3
    return len(timings) / sec, sum(t.output_tokens for t in timings) / sec


def good_requests(timings: list[ClientTiming], slo_ms: dict[str, float]) -> list[bool]:
    """건 SLO를 전부 지켰는지. 이름은 ttft, tpot, e2el만 받는다(serve.py는 itl을 받지 않는다)."""
    allowed = {"ttft", "tpot", "e2el"}
    if not set(slo_ms) <= allowed:
        raise ValueError(f"goodput SLO 이름은 {sorted(allowed)} 가운데 하나다: {sorted(slo_ms)}")
    return [all(getattr(t, k) <= v for k, v in slo_ms.items()) for t in timings]


def goodput(timings: list[ClientTiming], slo_ms: dict[str, float]) -> float:
    """SLO를 지킨 요청 수 / benchmark 시간(req/s)."""
    return sum(good_requests(timings, slo_ms)) / (duration_ms(timings) / 1e3)


def one_stall(n_tokens: int, base_ms: float = 20.0, stall_ms: float = 40.0) -> ClientTiming:
    """간격이 모두 base_ms이고 한 번만 stall_ms인 요청 하나(첫 간격이 멈춤)."""
    gaps = [stall_ms] + [base_ms] * (n_tokens - 2)
    times = tuple(np.cumsum([base_ms, *gaps]).tolist())
    return ClientTiming("stall", 0.0, times)


# ---------------------------------------------------------------- 2-1. server 쪽 이벤트 구간


@dataclass(frozen=True)
class ServerSpans:
    """stats.py가 요청 하나를 나누는 구간(ms)."""

    queue: float
    prefill: float
    decode: float
    inference: float
    inter_token: list[float]
    time_per_output_token: float


def server_spans(queued_ms: float, scheduled_ms: list[float], token_ms: list[float]) -> ServerSpans:
    """첫 SCHEDULED까지만 queue로 센다. preemption 뒤 다시 계산한 시간은 decode에 들어간다."""
    first, last = token_ms[0], token_ms[-1]
    decode = last - first
    return ServerSpans(
        queue=scheduled_ms[0] - queued_ms,
        prefill=first - scheduled_ms[0],
        decode=decode,
        inference=last - scheduled_ms[0],
        inter_token=[b - a for a, b in zip(token_ms, token_ms[1:], strict=False)],
        time_per_output_token=decode / (len(token_ms) - 1) if len(token_ms) > 1 else 0.0,
    )


# ---------------------------------------------------------------- 3. Prometheus text와 histogram

# vllm/v1/metrics/buckets.py의 inter-token latency 기본 경계 앞부분(초).
ITL_BUCKETS_HEAD = (0.01, 0.025, 0.05, 0.075, 0.1)

_SAMPLE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+(\S+)")
_LABEL = re.compile(r'(\w+)="([^"]*)"')

Labels = tuple[tuple[str, str], ...]


def parse_prom(text: str) -> dict[tuple[str, Labels], float]:
    """Prometheus text의 sample 줄을 {(이름, 정렬한 label): 값}으로 읽는다. 주석 줄은 건너뛴다.

    예) parse_prom('vllm:num_requests_running{model_name="m"} 3.0')
        -> {("vllm:num_requests_running", (("model_name", "m"),)): 3.0}
    """
    out: dict[tuple[str, Labels], float] = {}
    for line in text.splitlines():
        m = _SAMPLE.match(line)
        if not m or line.startswith("#"):
            continue
        labels = tuple(sorted(_LABEL.findall(m.group(2) or "")))
        out[(m.group(1), labels)] = float(m.group(3))
    return out


def histogram(samples: dict[tuple[str, Labels], float], name: str) -> list[tuple[float, float]]:
    """`name_bucket` sample들을 (le, 누적 개수) 목록으로 모은다. label이 여럿이면 le별로 더한다."""
    acc: dict[float, float] = {}
    for (metric, labels), v in samples.items():
        if metric != f"{name}_bucket":
            continue
        le = float(dict(labels)["le"])  # "+Inf"는 float("+Inf")로 읽힌다
        acc[le] = acc.get(le, 0.0) + v
    return sorted(acc.items())


def diff_hist(
    after: list[tuple[float, float]], before: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """누적 counter 두 장의 차이 = 그 사이에 들어온 표본만의 histogram."""
    b = dict(before)
    return [(le, c - b.get(le, 0.0)) for le, c in after]


def bucketize(samples_s: list[float], edges: Iterable[float]) -> list[tuple[float, int]]:
    """표본(초)을 le 경계에 누적 개수로 담는다. le = 이 값 이하인 표본 수."""
    a = np.asarray(samples_s)
    return [(le, int((a <= le + 1e-12).sum())) for le in edges]


def histogram_quantile(q: float, buckets: list[tuple[float, float]]) -> float:
    """Prometheus histogram_quantile(): q가 걸린 bucket 안에서 표본이 고르게 퍼져 있다고 보고 선형 보간.

    Args:
        q: 0~1 사이 분위.
        buckets: (le, 누적 개수) 오름차순. 마지막은 +Inf여야 한다.
    """
    total = buckets[-1][1]
    rank = q * total
    lower_le, lower_cnt = 0.0, 0.0
    for le, cnt in buckets:
        if cnt >= rank:
            if math.isinf(le):
                return lower_le  # +Inf bucket에 걸리면 바로 아래 경계를 낸다
            return lower_le + (le - lower_le) * (rank - lower_cnt) / (cnt - lower_cnt)
        lower_le, lower_cnt = le, cnt
    return float("nan")


# ---------------------------------------------------------------- 4. GPU 기록 읽기
# gpu/run_lesson.sh의 lesson_07이 남긴 파일: 부하 앞뒤의 /metrics 두 장과 client의 요청별 jsonl.

Samples = dict[tuple[str, Labels], float]

# client 지표(jsonl 열 이름)와 짝이 되는 server histogram. TPOT의 짝은 요청마다 하나씩 쌓이는
# request_time_per_output_token이고, token 간격마다 쌓이는 inter_token_latency는 ITL의 짝이다.
CLIENT_SERVER_PAIRS = (
    ("TTFT", "ttft_ms", "vllm:time_to_first_token_seconds"),
    ("TPOT", "tpot_ms", "vllm:request_time_per_output_token_seconds"),
    ("E2EL", "e2e_ms", "vllm:e2e_request_latency_seconds"),
)


@dataclass(frozen=True)
class LoadRow:
    """client(gpu/client.py load)가 요청 하나에 남긴 한 줄. 시간은 ms, 시각은 부하 시작 기준.

    tpot_ms = (e2e_ms - ttft_ms) / (output_tokens - 1)로 ClientTiming.tpot과 같은 규칙이다.
    """

    prompt_tokens: int
    output_tokens: int
    sent_ms: float
    ttft_ms: float
    tpot_ms: float
    e2e_ms: float
    max_itl_ms: float  # 이 요청의 ITL 가운데 가장 긴 것. 다른 요청의 prefill이 끼면 길어진다


def read_load(text: str) -> tuple[list[LoadRow], dict[str, float]]:
    """jsonl을 (요청별 줄, 합계 줄)로 읽는다. 합계 줄은 mode가 load_total인 한 줄이다.

    예) rows, total = read_load(Path("logs/l07-load.jsonl").read_text())
        len(rows) -> 32, total["req_per_s"] -> 26.84...
    """
    rows: list[LoadRow] = []
    total: dict[str, float] = {}
    names = [f.name for f in fields(LoadRow)]
    for line in text.splitlines():
        rec = json.loads(line)
        if rec["mode"] == "load_total":
            total = rec
        elif rec["mode"] == "load":
            rows.append(LoadRow(*(rec[n] for n in names)))
    return rows, total


def _metric_sum(s: Samples, name: str) -> float:
    """이름이 같은 sample을 label과 상관없이 더한다(finished_reason별 counter 등)."""
    return sum(v for (metric, _), v in s.items() if metric == name)


def counter_delta(after: Samples, before: Samples, name: str) -> float:
    """counter 하나가 두 장 사이에 늘어난 양. 예) vllm:num_preemptions_total."""
    return _metric_sum(after, name) - _metric_sum(before, name)


def hist_mean(after: Samples, before: Samples, name: str) -> tuple[float, float]:
    """histogram의 `_sum`과 `_count` 차이로 (표본 수, 평균 초)를 낸다.

    평균은 bucket 경계와 상관없이 정확하다. 분위는 bucket 안 보간이라 경계가 성기면 크게 빗나간다.
    """
    n = counter_delta(after, before, f"{name}_count")
    total_s = counter_delta(after, before, f"{name}_sum")
    return n, (total_s / n if n else 0.0)


def client_vs_server(rows: list[LoadRow], after: Samples, before: Samples) -> list[tuple]:
    """같은 부하를 client와 server가 본 값을 나란히 놓는다. 값은 모두 ms.

    Returns:
        (지표, client 평균, client p50, client p99, server 평균, server p50, server p99) 목록.
        server 평균은 _sum/_count, server 분위는 histogram_quantile()이다.
    """
    out = []
    for label, col, name in CLIENT_SERVER_PAIRS:
        c = aggregate([getattr(r, col) for r in rows])
        h = diff_hist(histogram(after, name), histogram(before, name))
        _, mean_s = hist_mean(after, before, name)
        q50, q99 = (histogram_quantile(q, h) * 1e3 for q in (0.5, 0.99))
        out.append((label, c.mean, c.median, c.p99, mean_s * 1e3, q50, q99))
    return out
