# 07. vLLM 지표 읽기: preemption 한 번은 benchmark와 /metrics의 어디에 남을까

## 배우는 것
- client는 streaming chunk가 도착한 시각만으로 TTFT, ITL, TPOT, E2EL을 계산한다. TPOT = (E2EL − TTFT) / (출력 token − 1)이고, ITL은 이어진 chunk의 간격이다. 한 chunk에 token이 여럿 묶이면 ITL은 길어지고 TPOT은 그대로다.
- 글의 요청 4개를 block 16개로 돌리면 preemption이 없고 goodput(TTFT 50 ms, TPOT 25 ms)은 33.33 req/s다. block 6개면 step 5에 D가 밀려나 D의 ITL이 [40, 20], TPOT이 30 ms가 되고 goodput은 21.43 req/s로 떨어진다. 평균 TPOT은 22.50 ms로 조금만 움직인다.
- 40 ms 멈춤 하나는 출력이 길수록 TPOT에서 옅어진다(3 token 30.00 ms, 256 token 20.08 ms). max ITL은 40 ms로 그대로 남는다.
- `/metrics`의 histogram은 누적 counter라 부하 앞뒤 두 장의 차이가 이번 부하의 분포다. `histogram_quantile()`은 bucket 안을 선형 보간하므로 bucket이 성기면 분위가 크게 빗나간다. 평균은 `_sum` / `_count`로 정확하게 구한다.
- 24GB GPU 한 장의 Qwen3-0.6B(vLLM 0.34.0)에 요청 32개를 동시 8로 보내면 client의 TTFT 평균은 56.94 ms, server는 54.12 ms다. server의 E2EL p50 보간값은 200.0 ms인데 실제 E2EL은 모두 284~313 ms다.

## 준비
- 앞 lesson: 03(continuous batching), 02(KV block과 preemption이 생기는 조건), 01(TTFT와 TPOT).
- 실행 환경: [CPU]. 저장소 루트에서 `make setup`을 한 번 돌린다. 노트북의 Step 5와 6은 저장된 GPU 기록(`logs/`)을 읽기만 한다. 기록을 새로 만들려면 [GPU 24GB]와 `../gpu/run_lesson.sh`가 필요하다.
- 파일
  - `prom_metrics.py`: preemption을 하는 작은 스케줄러(`simulate`), client 지표(`ClientTiming`, `summarize`, `throughput`, `goodput`, `one_stall`), server 구간(`server_spans`), Prometheus 읽기(`parse_prom`, `histogram`, `diff_hist`, `bucketize`, `histogram_quantile`), GPU 기록 읽기(`read_load`, `counter_delta`, `hist_mean`, `client_vs_server`).
  - `run.py`: 요청별 표, 집계 표, goodput, 멈춤 표를 찍는다. `--logs`를 주면 GPU 기록의 client와 server 표를 찍는다.
  - `test_prom_metrics.py`: 두 글의 표와 GPU 기록의 숫자를 지키는 테스트.
  - `walkthrough.ipynb`: chunk 시각부터 GPU의 /metrics까지 따라가는 노트북.
  - `exercises.md`, `solutions/`: 과제와 답, 답을 확인하는 코드.
  - `logs/`: GPU 실행 기록. `env.txt`(실행 환경), `l07-before.metrics.txt`와 `l07-after.metrics.txt`(부하 앞뒤의 /metrics), `l07-load.jsonl`(요청별 TTFT·TPOT·E2EL·max ITL과 부하 합계), `l07.server-excerpt.log`(서버 시작 로그의 요점).

## 돌리기
이 폴더에서 돌린다.

```bash
cd tracks/02-serving-engine/07-vllm-metrics
uv run python run.py                                   # 글의 값: block 16개와 6개, goodput ttft:50 tpot:25
uv run python run.py --blocks 3 4 5 6 7 8              # block 수를 바꾸면 preemption과 goodput이 어떻게 바뀌나
uv run python run.py --goodput ttft:50 e2el:100        # SLO를 바꾸면
uv run python run.py --logs logs                       # GPU 기록: client와 server가 본 같은 부하
uv run pytest                                          # 글과 기록의 숫자를 지키는 테스트
uv run python -m solutions.check                       # 과제 답 확인
uv run jupyter lab walkthrough.ipynb
```

GPU 기록을 다시 만들 때(24GB GPU 한 장, vLLM 0.34.0 이미지와 Qwen3-0.6B를 미리 받아 둔다):

```bash
GPU=0 bash ../gpu/run_lesson.sh 07 ./out   # /metrics를 긁고, 요청 32개를 동시 8로 보내고, 다시 긁는다
```

요청은 prompt 512 token, 출력 64 token이다. prefix caching은 끄고 띄운다(같은 prompt 조각이 TTFT를 줄이지 않게).

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `prom_metrics.py` 머리 docstring | vLLM의 어느 파일에 대응하는지, 줄인 것 |
| 2 | `prom_metrics.py` `simulate`, `_schedule_running` | block이 모자라면 running의 맨 뒤를 밀어내고 처음부터 다시 계산한다 |
| 3 | `prom_metrics.py` `ClientTiming` | chunk 시각에서 TTFT, ITL, TPOT, E2EL을 내는 규칙 |
| 4 | `prom_metrics.py` `summarize`, `throughput`, `goodput` | 요청마다 표본 하나(TTFT, TPOT)와 간격마다 표본 하나(ITL)의 차이 |
| 5 | `prom_metrics.py` `server_spans` | server가 요청 하나를 queue, prefill, decode로 나누는 법 |
| 6 | `prom_metrics.py` `parse_prom`, `diff_hist`, `histogram_quantile` | 누적 counter의 차이와 bucket 안 보간 |
| 7 | `prom_metrics.py` `hist_mean`, `client_vs_server` | 평균은 정확하고 분위는 bucket에 묶인다 |
| 8 | `../gpu/run_lesson.sh` `lesson_07`, `../gpu/client.py` `cmd_load` | GPU 기록을 만든 순서와 client의 시계 |

## 바꿔 보기
1. `--blocks 5`로 돌리면 밀려나는 요청이 D가 아니라 C로 바뀐다. `--blocks 3 4`에서는 preemption이 한 번인데도 goodput이 9.09, 8.33 req/s까지 떨어진다. 나빠진 지표가 TPOT인지 TTFT인지 표에서 찾는다.
2. `--stall-n 3 8 64`처럼 출력 길이를 바꿔 멈춤 하나가 TPOT과 P99 ITL에 얼마나 남는지 본다. P99.9 ITL은 표본이 1,000개를 넘어야 멈춤을 놓치기 시작한다.
3. `P.bucketize(samples, edges)`로 GPU 기록의 E2EL을 다른 경계에 담아 본다. 경계를 25 ms 간격으로 두면 p50 보간값이 200.0 ms에서 291.67 ms로 실제(294.06 ms)에 가까워진다.

## 예상 결과
`uv run python run.py --blocks 6`의 출력(요청별 표, 집계, goodput).

```
[num_blocks=6] preemption: [(5, ['D'])]
req  sent                               token_ms  TTFT                            ITL  TPOT  E2EL
  A   0.0 [20.0, 40.0, 60.0, 80.0, 100.0, 120.0]  20.0 [20.0, 20.0, 20.0, 20.0, 20.0]  20.0 120.0
  B   0.0                           [40.0, 60.0]  40.0                         [20.0]  20.0  60.0
  C  20.0              [40.0, 60.0, 80.0, 100.0]  20.0             [20.0, 20.0, 20.0]  20.0  80.0
  D  40.0                   [80.0, 120.0, 140.0]  40.0                   [40.0, 20.0]  30.0 100.0
metric  n  mean  median   P99
  TTFT  4 30.00    30.0  40.0
  TPOT  4 22.50    20.0  29.7
   ITL 11 21.82    20.0  38.0
  E2EL  4 90.00    90.0 119.4
throughput 28.57 req/s, 107.14 tok/s | goodput {'ttft': 50.0, 'tpot': 25.0} A:O B:O C:O D:X = 21.43 req/s
```

- block 16개면 D의 token이 80, 100, 120 ms에 와서 throughput은 33.33 req/s, 125.00 tok/s, goodput은 33.33 req/s다.
- 멈춤 표의 TPOT은 출력 3, 16, 64, 256 token에서 30.00, 21.33, 20.32, 20.08 ms다. max ITL은 모두 40.0 ms다.
- GPU 기록(24GB GPU 한 장, vLLM 0.34.0, Qwen3-0.6B, util 0.35, 요청 32개를 동시 8로, prompt 512, 출력 64, 단위 ms). `uv run python run.py --logs logs`의 표다.

| 지표 | client 평균 | client p50 | client p99 | server 평균 | server p50(보간) | server p99(보간) |
|---|---|---|---|---|---|---|
| TTFT | 56.94 | 62.20 | 88.89 | 54.12 | 60.0 | 98.4 |
| TPOT | 3.80 | 3.76 | 4.45 | 3.82 | 5.0 | 9.9 |
| E2EL | 296.58 | 294.06 | 312.79 | 294.38 | 200.0 | 492.0 |

- 처리량은 26.84 req/s, 1,718 token/s다. counter 증가량은 prompt token 16,384(32 × 512), 출력 token 2,048(32 × 64), ITL 표본 2,016(32 × 63)이다.
- preemption은 0이다. KV cache가 54,784 token이라 동시 8개(8 × 576 = 4,608 token)로는 block이 모자라지 않는다. 글의 preemption은 CPU 모형(block 6개)으로 본다.
- 요청별 가장 긴 ITL의 중앙값은 20.48 ms로 TPOT 중앙값 3.76 ms의 5배를 넘는다. 다른 요청의 prefill이 decode 사이에 끼는 순간이 TPOT 평균에 묻힌다.
- `uv run pytest`는 이 폴더의 테스트 33개가 모두 통과한다.

GPU 기록은 측정 환경 하나에서 한 번 잰 값이다. client와 server의 차이(TTFT 2.82 ms)는 HTTP와 토큰화 같은 엔진 바깥의 시간이라 환경에 따라 달라진다.

## 더 읽기
- 블로그 글: 「preemption 한 번은 benchmark 결과의 어디에 남을까?」(vLLM 지표와 벤치마크 읽기 1/4), 「성능 지표와 benchmark - TTFT·TPOT·ITL·Goodput」 ([blog.dorae222.com](https://blog.dorae222.com))
- vLLM 문서, Metrics(지표 이름과 뜻): https://github.com/vllm-project/vllm/blob/v0.34.0/docs/usage/metrics.md
- vLLM 설계 문서, Metrics(구간을 나누는 이벤트): https://github.com/vllm-project/vllm/blob/v0.34.0/docs/design/metrics.md
- vLLM benchmark의 지표 계산(v0.34.0): https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/benchmarks/serve.py
- vLLM server 쪽 구간과 histogram 경계(v0.34.0): https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/metrics/stats.py, https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/metrics/buckets.py
- vLLM 스케줄러의 preemption(v0.34.0): https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/scheduler.py
- Prometheus 문서, `histogram_quantile()`: https://prometheus.io/docs/prometheus/latest/querying/functions/
