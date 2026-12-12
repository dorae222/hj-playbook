# 03. continuous batching: batch를 step마다 다시 짜면 누가 덜 기다릴까

## 배우는 것
- static batching은 처음 짠 batch가 모두 끝나야 새 요청을 받는다. continuous batching은 step마다 batch를 다시 짜서 끝난 요청의 자리에 기다리던 요청을 바로 넣는다.
- vLLM 스케줄러의 step 규칙: 이미 도는 요청(running)을 먼저 넣고, 남은 자리(`max_num_seqs`)와 token budget(`max_num_batched_tokens`) 안에서 기다리는 요청(waiting)을 도착 순서로 넣는다. budget보다 긴 prompt는 잘라 넣는다.
- 글의 요청 넷(`max_num_seqs` 3, budget 8)에서 static은 10 step·기다림 11 step·step당 요청 1.70개, continuous는 6 step·기다림 2 step·step당 요청 2.67개다.
- Triton dynamic batching은 요청이 실행 한 번에 끝나는 모델의 방식이다. `max_queue_delay`를 늘리면 batch는 커지지만 요청이 드문드문 오면 기다린 만큼 latency만 는다(5 ms → 8 ms).
- 24GB GPU 한 장에서 같은 요청 64개를 `max_num_seqs` 1, 8, 64로 보내면 TTFT 중앙값은 10,270 → 1,582 → 199 ms로 줄고, TPOT는 2.48 → 3.19 → 7.21 ms로 는다. 처리량은 3.07 → 18.04 → 56.11 req/s다.

## 준비
- 앞 lesson: 01(prefill과 decode, TTFT와 TPOT), 02(KV cache block).
- 실행 환경: [CPU]. 저장소 루트에서 `make setup`을 한 번 돌린다. 노트북의 Step 6은 저장된 GPU 기록(`logs/`)을 읽기만 한다. 기록을 새로 만들려면 [GPU 24GB]와 `../gpu/run_lesson.sh`가 필요하다.
- 파일
  - `batching.py`: 요청(`Req`)과 글의 요청 넷(`PAPER_REQS`), step 모형(`run_continuous`, `run_static`), Triton 모형(`dynamic_batching`, `linear_exec_ms`, `latencies`).
  - `run.py`: 두 방식의 step 표와 dynamic batching의 delay 표를 출력한다.
  - `test_batching.py`: 글의 표와 GPU 기록의 숫자를 지키는 테스트.
  - `walkthrough.ipynb`: 작은 예부터 GPU 기록까지 따라가는 노트북.
  - `exercises.md`, `solutions/`: 과제와 답, 답을 확인하는 코드.
  - `logs/`: GPU 실행 기록. `env.txt`(실행 환경), `l03-seqs{1,8,64}.jsonl`(요청마다 TTFT·TPOT·e2e와 전체 처리량), `l03-seqs*.server-excerpt.log`(서버 시작 로그의 요점).

## 돌리기
이 폴더에서 돌린다.

```bash
cd tracks/02-serving-engine/03-continuous-batching
uv run python run.py                                    # 글의 예: max_num_seqs 3, budget 8
uv run python run.py --max-num-seqs 4 --budget 16
uv run python run.py --delays 0 1 2 3 4 --max-batch-size 2
uv run pytest                                           # 글과 기록의 숫자를 지키는 테스트
uv run python -m solutions.check                        # 과제 답 확인
uv run jupyter lab walkthrough.ipynb
```

GPU 기록을 다시 만들 때(24GB GPU 한 장, vLLM 0.34.0 이미지와 Qwen3-0.6B를 미리 받아 둔다):

```bash
GPU=0 bash ../gpu/run_lesson.sh 03 ./out   # max_num_seqs 1, 8, 64로 한 번씩 띄워 요청 64개(prompt 256, 출력 128)를 보낸다
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `batching.py` 머리 docstring | step 모형의 규칙 셋과 실제 vLLM에서 줄인 것 |
| 2 | `batching.py` `Req`, `PAPER_REQS` | 요청 하나가 계산할 token 수 = prompt + 생성 - 1 |
| 3 | `batching.py` `_plan_step` | running 먼저, 그다음 waiting을 자리와 budget 안에서. budget보다 긴 prompt는 잘라 넣는 `min(..., budget)` |
| 4 | `batching.py` `_apply` | prompt를 다 계산한 step에 첫 token이 나오는 조건 |
| 5 | `batching.py` `run_continuous`, `run_static` | 두 방식의 차이는 batch를 다시 짜는 시점 한 곳(`if not batch:`) |
| 6 | `batching.py` `dynamic_batching`, `latencies` | batch가 차거나 첫 요청이 `max_queue_delay`만큼 기다리면 실행 |
| 7 | `run.py` `main` | 손잡이(`--max-num-seqs`, `--budget`, `--max-batch-size`, `--delays`) |
| 8 | `../gpu/run_lesson.sh` `lesson_03`, `../gpu/client.py` | GPU 기록을 만든 명령과 요청마다 잰 값 |

## 바꿔 보기
1. `--max-num-seqs 1`로 돌리면 continuous도 static처럼 요청이 하나씩 돈다. step 수(15)와 기다림(23)을 노트북 Step 4의 표와 맞춰 본다.
2. `--budget 4`로 줄이면 A의 prompt 6 token이 두 step에 나뉜다. 첫 token이 언제 나오는지와 전체 step 수가 어떻게 바뀌는지 본다.
3. `--delays 0 1 2 --max-batch-size 2`로 batch 크기를 줄이면 delay 1 ms만으로 batch가 찬다(과제 3).

## 예상 결과
`uv run python run.py`의 출력(continuous 표와 끝).

```
[continuous]
step  scheduled              sampled   finished  waiting
   1  A:6 B:2                A         -         -
   2  A:1 B:1 C:6            A B C     -         -
   3  A:1 B:1 C:1            A B C     B         D
   4  A:1 C:1 D:4            A C D     -         -
   5  A:1 C:1 D:1            A C D     C         -
   6  A:1 D:1                A D       A D       -
(첫 token, 끝) A (1, 6), B (2, 3), C (2, 5), D (4, 6)
6 step, 기다린 step 합 2, step당 요청 2.67
[dynamic batching] 도착 0, 1, 2, 3 ms, 실행 4 + 1·n ms
delay  batch          mean latency  last
    0  A / BCD                8.75    12
    1  AB / CD                8.50    13
    2  ABC / D                8.75    14
    3  ABCD                   9.50    11
    4  ABCD                   9.50    11
```

- static은 `10 step, 기다린 step 합 11, step당 요청 1.70`이다. C와 D는 A가 끝나는 step 6까지 기다려 첫 token이 step 7, 8에 나온다.
- GPU 기록(24GB GPU 한 장, vLLM 0.34.0, Qwen3-0.6B, util 0.35, 요청 64개를 한꺼번에, prompt 256 · 출력 128 token):

| max_num_seqs | TTFT 중앙값 | TPOT 중앙값 | e2e 중앙값 | 전체 시간 | req/s | 출력 token/s | KV cache |
|---|---|---|---|---|---|---|---|
| 1 | 10,270.64 ms | 2.48 ms | 10,586 ms | 20.83 s | 3.07 | 393.22 | 968 block |
| 8 | 1,582.35 ms | 3.19 ms | 1,993 ms | 3.55 s | 18.04 | 2,309.31 | 960 block |
| 64 | 199.09 ms | 7.21 ms | 1,115 ms | 1.14 s | 56.11 | 7,182.09 | 936 block |

- 자리가 늘면 기다림이 줄어 TTFT가 크게 줄고, 한 step에 도는 요청이 늘어 TPOT는 는다. 요청 하나의 decode는 느려져도 전체 처리량은 18.3배가 된다.
- `max_num_seqs`가 크면 CUDA graph를 더 많은 batch 크기로 잡아(0.04 → 0.18 GiB) KV cache block이 조금 준다.
- seqs 64의 TTFT가 0.1~0.35초 사이에서 작은 계단을 이루는 것은 요청 64개의 prompt(각 256 token)가 token budget에 맞춰 여러 step에 나뉘어 들어가기 때문으로 보인다. 이 기록의 기동 로그에는 budget 값이 남아 있지 않다.
- `uv run pytest`는 이 폴더의 테스트 17개가 모두 통과한다.

GPU 기록은 측정 환경 하나의 값이다. 같은 급의 GPU라도 driver, vLLM 판, attention backend에 따라 TTFT와 TPOT가 달라진다. 비교할 때는 같은 환경에서 `max_num_seqs`만 바꾼 값끼리 본다.

## 더 읽기
- 블로그 글: 「batch를 step마다 다시 짜면 누가 덜 기다릴까?」, 「Triton의 dynamic batching은 continuous batching과 무엇이 다를까?」 ([blog.dorae222.com](https://blog.dorae222.com))
- Yu 외, "Orca: A Distributed Serving System for Transformer-Based Generative Models", OSDI 2022. https://www.usenix.org/conference/osdi22/presentation/yu
- vLLM 스케줄러(v0.34.0): https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/scheduler.py
- Triton dynamic batcher: https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html
