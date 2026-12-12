"""vLLM OpenAI 호환 서버에 요청을 보내고 token이 도착한 시각을 재는 작은 client.

표준 라이브러리만 쓴다. 그래서 vLLM 이미지 안(`docker exec`)에서도, 아무 Python 3.12에서도 돈다.

하는 일(subcommand)
- latency: prompt 길이마다 요청 하나씩을 차례로 보내 TTFT와 TPOT를 잰다(lesson 01).
- load: 요청 N개를 동시에 C개씩 보내 처리량과 요청별 시간을 잰다(lesson 03, 06, 07).
- interference: decode 중인 요청 하나 옆에 긴 prompt를 넣어 decode의 token 간격을 잰다(lesson 04).
- text: 글로 된 prompt 하나를 greedy로 생성해 출력 글자와 시간을 남긴다(lesson 05, 06).
- metrics: /metrics의 `vllm:` 줄을 그대로 출력한다(lesson 02, 05, 07).

결과는 한 줄에 JSON 하나(JSON Lines)로 stdout에 쓴다. 시간 단위는 모두 ms다.

짝이 되는 실제 코드: vLLM v0.34.0 `vllm/benchmarks/serve.py`(benchmark client)와
`vllm/benchmarks/lib/endpoint_request_func.py`(stream을 읽으며 TTFT·ITL을 재는 부분).
https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/benchmarks/lib/endpoint_request_func.py
실제 benchmark는 aiohttp로 비동기 요청을 보내고 도착 간격을 Poisson 분포로 뽑는다.
여기서는 thread로 보내고 도착 간격은 두지 않는다(전부 한꺼번에 또는 차례로).
"""

from __future__ import annotations

import argparse
import http.client
import json
import random
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

# 서버 주소. client를 서버 컨테이너 안에서 돌리므로 localhost다. 실제: vllm serve의 기본 포트 8000.
HOST, PORT = "127.0.0.1", 8000
# vllm serve --served-model-name 으로 붙인 이름.
MODEL_NAME = "qwen3-0.6b"
# 무작위 prompt에 쓸 token id 범위. Qwen3 tokenizer의 특수 token(151643 이상)을 피한다.
TOKEN_ID_LOW, TOKEN_ID_HIGH = 1000, 100_000
# 한 요청을 기다리는 최대 시간(초). 긴 prompt 여러 개가 겹쳐도 넘지 않을 만큼.
TIMEOUT_S = 600


@dataclass
class Timing:
    """요청 하나의 시간 기록.

    Attributes:
        prompt_tokens: 서버가 센 prompt token 수(usage).
        output_tokens: 서버가 센 생성 token 수(usage).
        sent_ms: 요청을 보낸 시각(실험 시작 기준 ms).
        chunk_ms: stream chunk가 도착한 시각들(실험 시작 기준 ms). chunk 하나에 token이 여럿일 수 있다.
        text: 생성한 글자(text 모드에서만 채운다).
    """

    prompt_tokens: int = 0
    output_tokens: int = 0
    sent_ms: float = 0.0
    chunk_ms: list[float] = field(default_factory=list)
    text: str = ""

    @property
    def ttft_ms(self) -> float:
        """첫 chunk까지 걸린 시간."""
        return self.chunk_ms[0] - self.sent_ms

    @property
    def e2e_ms(self) -> float:
        """마지막 chunk까지 걸린 시간."""
        return self.chunk_ms[-1] - self.sent_ms

    @property
    def tpot_ms(self) -> float:
        """첫 token 뒤 token 하나에 걸린 평균 시간 = (E2E - TTFT) / (출력 token - 1)."""
        # 실제: vllm bench serve도 같은 식으로 TPOT를 낸다. token이 하나뿐이면 정의하지 않는다(0).
        if self.output_tokens <= 1:
            return 0.0
        return (self.e2e_ms - self.ttft_ms) / (self.output_tokens - 1)

    def summary(self) -> dict:
        """JSON으로 쓸 요약. chunk 시각 목록은 길어서 간격(ITL)으로 바꿔 넣는다."""
        itl = [b - a for a, b in zip(self.chunk_ms, self.chunk_ms[1:], strict=False)]
        out = asdict(self)
        out.update(ttft_ms=self.ttft_ms, tpot_ms=self.tpot_ms, e2e_ms=self.e2e_ms, itl_ms=itl)
        del out["chunk_ms"]
        return out


def random_prompt(n: int, rng: random.Random) -> list[int]:
    """token id n개짜리 무작위 prompt. prefix cache가 맞지 않게 요청마다 다르게 뽑는다."""
    return [rng.randrange(TOKEN_ID_LOW, TOKEN_ID_HIGH) for _ in range(n)]


def stream_request(
    prompt: list[int] | str, max_tokens: int, t0: float, ignore_eos: bool = True
) -> Timing:
    """/v1/completions에 stream 요청 하나를 보내고 chunk 도착 시각을 모은다.

    Args:
        prompt: token id 목록(길이를 정확히 맞출 때) 또는 글자.
        max_tokens: 생성할 token 수의 상한.
        t0: 실험 시작 시각(time.perf_counter()).
        ignore_eos: True면 EOS가 나와도 max_tokens까지 생성한다(길이를 고정하려고).

    Returns:
        Timing. temperature 0(greedy)으로 생성한다.
    """
    body = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "ignore_eos": ignore_eos,
        # 마지막 chunk에 usage(token 수)를 넣어 달라고 한다.
        "stream_options": {"include_usage": True},
    }
    timing = Timing()
    conn = http.client.HTTPConnection(HOST, PORT, timeout=TIMEOUT_S)
    timing.sent_ms = (time.perf_counter() - t0) * 1e3
    conn.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
    resp = conn.getresponse()
    for raw in resp:
        _read_sse_line(raw, timing, t0)
    conn.close()
    return timing


def _read_sse_line(raw: bytes, timing: Timing, t0: float) -> None:
    """server-sent event 한 줄을 읽어 timing에 더한다."""
    line = raw.strip()
    if not line.startswith(b"data: ") or line == b"data: [DONE]":
        return
    obj = json.loads(line[len(b"data: ") :])
    if obj.get("usage"):
        # usage는 choices가 빈 마지막 chunk에 온다.
        timing.prompt_tokens = obj["usage"]["prompt_tokens"]
        timing.output_tokens = obj["usage"]["completion_tokens"]
    if obj.get("choices"):
        # 글자가 비어 있는 chunk(UTF-8 조각을 기다리는 token)도 엔진의 한 step이므로 시각을 남긴다.
        timing.chunk_ms.append((time.perf_counter() - t0) * 1e3)
        timing.text += obj["choices"][0].get("text") or ""


def emit(record: dict) -> None:
    """JSON 한 줄을 stdout에 쓴다."""
    print(json.dumps(record, ensure_ascii=False), flush=True)


def cmd_latency(args: argparse.Namespace) -> None:
    """prompt 길이마다 요청을 하나씩 차례로 보낸다. 앞의 warmup 요청은 기록하지 않는다."""
    rng = random.Random(args.seed)
    t0 = time.perf_counter()
    # warmup: CUDA graph와 kernel을 한 번씩 거치게 해 첫 측정이 튀지 않게 한다.
    stream_request(random_prompt(64, rng), 8, t0)
    for n in args.prompt_lens:
        for rep in range(args.repeats):
            t = stream_request(random_prompt(n, rng), args.max_tokens, t0)
            emit({"mode": "latency", "prompt_len": n, "rep": rep, **_short(t)})


def _short(t: Timing) -> dict:
    """ITL 목록을 뺀 요약."""
    s = t.summary()
    itl = s.pop("itl_ms")
    s["max_itl_ms"] = max(itl) if itl else 0.0
    s.pop("text")
    return s


def cmd_load(args: argparse.Namespace) -> None:
    """요청 N개를 동시에 C개까지 보낸다. 끝나면 전체 처리량 한 줄을 더 쓴다."""
    rng = random.Random(args.seed)
    prompts = [random_prompt(args.prompt_len, rng) for _ in range(args.num_requests)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(stream_request, p, args.max_tokens, t0) for p in prompts]
        timings = [f.result() for f in futures]
    wall_ms = (time.perf_counter() - t0) * 1e3
    for i, t in enumerate(timings):
        emit({"mode": "load", "req": i, **_short(t)})
    out_tokens = sum(t.output_tokens for t in timings)
    emit(
        {
            "mode": "load_total",
            "num_requests": args.num_requests,
            "concurrency": args.concurrency,
            "wall_ms": wall_ms,
            # 처리량: 끝난 요청 수와 생성 token 수를 벽시계 시간으로 나눈다.
            "req_per_s": args.num_requests / wall_ms * 1e3,
            "output_tok_per_s": out_tokens / wall_ms * 1e3,
            "mean_ttft_ms": statistics.fmean(t.ttft_ms for t in timings),
            "mean_tpot_ms": statistics.fmean(t.tpot_ms for t in timings),
        }
    )


def cmd_interference(args: argparse.Namespace) -> None:
    """decode 중인 요청 하나 옆에 긴 prompt 요청을 차례로 넣고, decode 쪽 token 간격을 남긴다."""
    rng = random.Random(args.seed)
    t0 = time.perf_counter()
    stream_request(random_prompt(64, rng), 8, t0)  # warmup
    result: dict[str, Timing] = {}
    decoder = threading.Thread(
        target=lambda: result.update(
            decode=stream_request(random_prompt(64, rng), args.decode_tokens, t0)
        )
    )
    decoder.start()
    longs = []
    # decode가 자리를 잡을 때까지 기다렸다가 긴 prompt를 하나씩 넣는다(앞의 것이 끝나면 다음 것).
    for _ in range(args.num_long):
        time.sleep(args.gap_s)
        longs.append(stream_request(random_prompt(args.long_len, rng), 1, t0))
    decoder.join()
    dec = result["decode"]
    emit(
        {
            "mode": "decode",
            "sent_ms": dec.sent_ms,
            "chunk_ms": dec.chunk_ms,
            "output_tokens": dec.output_tokens,
        }
    )
    for i, t in enumerate(longs):
        emit(
            {
                "mode": "long",
                "req": i,
                "sent_ms": t.sent_ms,
                "ttft_ms": t.ttft_ms,
                "prompt_tokens": t.prompt_tokens,
            }
        )


def cmd_text(args: argparse.Namespace) -> None:
    """글로 된 prompt(파일)를 greedy로 생성한다. 같은 요청을 repeats번 보내 시간을 모은다."""
    with open(args.prompt_file, encoding="utf-8") as f:
        prompt = f.read()
    t0 = time.perf_counter()
    stream_request("Hello", 8, t0, ignore_eos=False)  # warmup
    for rep in range(args.repeats):
        t = stream_request(prompt, args.max_tokens, t0, ignore_eos=args.ignore_eos)
        s = _short(t)
        s["text"] = t.text
        emit({"mode": "text", "name": args.name, "rep": rep, **s})


def cmd_metrics(args: argparse.Namespace) -> None:
    """/metrics에서 `vllm:`로 시작하는 줄(과 그 HELP, TYPE 줄)만 그대로 출력한다."""
    conn = http.client.HTTPConnection(HOST, PORT, timeout=60)
    conn.request("GET", "/metrics")
    body = conn.getresponse().read().decode()
    conn.close()
    for line in body.splitlines():
        # python_gc 같은 process 지표는 빼고 vLLM 지표만 남긴다.
        if (
            line.startswith("vllm:")
            or line.startswith("# HELP vllm:")
            or line.startswith("# TYPE vllm:")
        ):
            print(line)


def build_parser() -> argparse.ArgumentParser:
    """subcommand마다 손잡이를 둔다."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=0, help="무작위 prompt의 seed")
    sub = p.add_subparsers(dest="cmd", required=True)
    lat = sub.add_parser("latency")
    lat.add_argument("--prompt-lens", type=int, nargs="+", default=[16, 128, 512, 1024, 2048, 4096])
    lat.add_argument("--max-tokens", type=int, default=128)
    lat.add_argument("--repeats", type=int, default=3)
    load = sub.add_parser("load")
    load.add_argument("--num-requests", type=int, default=64)
    load.add_argument("--concurrency", type=int, default=64)
    load.add_argument("--prompt-len", type=int, default=256)
    load.add_argument("--max-tokens", type=int, default=128)
    itf = sub.add_parser("interference")
    itf.add_argument("--decode-tokens", type=int, default=600)
    itf.add_argument("--long-len", type=int, default=7680)
    itf.add_argument("--num-long", type=int, default=3)
    itf.add_argument("--gap-s", type=float, default=0.5)
    txt = sub.add_parser("text")
    txt.add_argument("--prompt-file", required=True)
    txt.add_argument("--name", default="text")
    txt.add_argument("--max-tokens", type=int, default=256)
    txt.add_argument("--repeats", type=int, default=3)
    txt.add_argument("--ignore-eos", action="store_true")
    sub.add_parser("metrics")
    return p


def main(argv: list[str] | None = None) -> None:
    """subcommand를 골라 돈다."""
    args = build_parser().parse_args(argv)
    handlers = {
        "latency": cmd_latency,
        "load": cmd_load,
        "interference": cmd_interference,
        "text": cmd_text,
        "metrics": cmd_metrics,
    }
    handlers[args.cmd](args)


if __name__ == "__main__":
    main(sys.argv[1:])
