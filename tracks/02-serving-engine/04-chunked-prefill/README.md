# 04. chunked prefill: 긴 prompt를 잘라 넣으면 decode는 무엇을 얻을까

## 배우는 것
- token budget(`--max-num-batched-tokens`)이 한 step에 계산할 token을 묶는다. decode 요청이 먼저 1씩 받고, 남은 budget이 prompt 조각이 된다. decode 요청 n개 옆의 prompt L token은 ceil(L / (B − n)) step에 나뉜다.
- 글의 요청 넷에서 budget 24와 8은 모두 8 step, 48 token이다. 한 step의 최대는 22에서 8로 줄고, 대가로 긴 요청 C의 첫 token이 step 2에서 5로 늦어진다.
- 나눠도 Attention의 Query-Key 쌍의 합(prompt 20이면 210)은 같다. 뒤 조각이 앞 조각의 KV를 다시 읽는 몫(6, 6, 6, 2면 36)이 는다.
- P/D 분리 글의 모형(decode step 20 ms, prompt token당 0.05 ms)에서 512 token씩 잘라 넣으면 가장 긴 ITL은 prompt 길이와 상관없이 45.6 ms에서 멈춘다.
- 24GB GPU 한 장에서 7,680 token prompt가 끼어들면 decode의 가장 긴 간격은 budget 8,192에서 211.4 ms, 512에서 26.4 ms다. 긴 prompt의 TTFT는 약 221 ms에서 약 293 ms로 는다.

## 준비
- 앞 lesson: 01(prefill과 decode, TTFT와 ITL), 03(continuous batching의 step 규칙).
- 실행 환경: [CPU]. 저장소 루트에서 `make setup`을 한 번 돌린다. 노트북의 Step 6은 저장된 GPU 기록(`logs/`)을 읽기만 한다. 기록을 새로 만들려면 [GPU 24GB]와 `../gpu/run_lesson.sh`가 필요하다.
- 파일
  - `chunked_prefill.py`: 글의 요청 넷(`POST_REQS`), step 모형(`simulate`, `Run.chunks`), 조각 수 식(`prefill_steps`), Attention의 일(`attention_work`), 가장 긴 ITL 모형(`step_ms`, `max_itl_ms`), GPU 기록 읽기(`token_gaps_ms`, `stalls`).
  - `run.py`: 두 budget의 step 표, budget sweep, Attention의 일, 가장 긴 ITL 표를 출력한다.
  - `test_chunked_prefill.py`: 두 글의 표와 GPU 기록의 숫자를 지키는 테스트.
  - `walkthrough.ipynb`: 작은 예부터 GPU 기록까지 따라가는 노트북.
  - `exercises.md`, `solutions/`: 과제와 답, 답을 확인하는 코드.
  - `logs/`: GPU 실행 기록. `env.txt`(실행 환경), `l04-budget{512,8192}.jsonl`(decode 요청의 token 시각과 긴 prompt의 TTFT), `l04-budget*.server-excerpt.log`(서버 시작 로그의 요점).

## 돌리기
이 폴더에서 돌린다.

```bash
cd tracks/02-serving-engine/04-chunked-prefill
uv run python run.py                                 # 글의 예: budget 24와 8
uv run python run.py --budgets 24 8 --no-chunk       # 끄면 budget 8에는 C가 들어가지 못한다
uv run python run.py --budgets 10 --sweep 9 10 11
uv run pytest                                        # 글과 기록의 숫자를 지키는 테스트
uv run python -m solutions.check                     # 과제 답 확인
uv run jupyter lab walkthrough.ipynb
```

GPU 기록을 다시 만들 때(24GB GPU 한 장, vLLM 0.34.0 이미지와 Qwen3-0.6B를 미리 받아 둔다):

```bash
GPU=0 bash ../gpu/run_lesson.sh 04 ./out   # budget 512, 8192로 한 번씩 띄워, decode 하나 옆에 7,680 token prompt를 세 번 넣는다
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `chunked_prefill.py` 머리 docstring | vLLM의 `min(num_new_tokens, token_budget)` 한 줄과 줄인 것 |
| 2 | `chunked_prefill.py` `_take`, `_plan` | running 먼저 budget을 받고, 남은 budget으로 waiting을 받는 순서. 끄면(`chunked=False`) 남은 budget보다 긴 prompt는 받지 않는다 |
| 3 | `chunked_prefill.py` `simulate`, `_account` | prompt를 다 계산한 step에 첫 token이 나오는 조건 |
| 4 | `chunked_prefill.py` `Run.chunks`, `prefill_steps` | 조각 목록과 ceil(L / (B − n)) |
| 5 | `chunked_prefill.py` `attention_work` | 조각 c개, 앞에 p개일 때 쌍 수 c·p + c(c+1)/2와 다시 읽는 KV p |
| 6 | `chunked_prefill.py` `step_ms`, `max_itl_ms` | P/D 분리 글의 직선 모형 |
| 7 | `chunked_prefill.py` `token_gaps_ms`, `stalls` | GPU 기록의 token 시각을 간격으로 바꾸고 긴 간격을 고르는 곳 |
| 8 | `../gpu/client.py` `cmd_interference` | GPU 기록을 만든 부하: decode 하나 옆에 긴 prompt를 0.5초 간격으로 |

## 바꿔 보기
1. `--sweep 6 7 8 9 10`으로 budget을 1씩 바꾸면 조각 크기(B − 2)와 C의 첫 token이 어디서 바뀌는지 본다.
2. `--no-chunk --budgets 22 21`로 돌려 본다. 22(prompt 20 + decode 2)면 C가 step 2에 들어가지만, 21이면 A와 B가 끝난 뒤 step 9에야 들어가고 D도 그 뒤에 선다.
3. `--chunk 256`으로 가장 긴 ITL 표를 다시 내고, 20 + 0.05 × 256 = 32.8 ms인지 본다.

## 예상 결과
`uv run python run.py`의 출력(budget 8 표와 sweep).

```
[max_num_batched_tokens=8]
step  scheduled          total  sampled  finished  waiting
   1  A:3 B:3                6  A B      -         -
   2  A:1 B:1 C:6            8  A B      -         -
   3  A:1 B:1 C:6            8  A B      -         D
   4  A:1 B:1 C:6            8  A B      -         D
   5  A:1 B:1 C:2 D:4        8  A B C D  -         -
   6  A:1 B:1 C:1 D:1        4  A B C D  -         -
   7  A:1 B:1 C:1 D:1        4  A B C D  C D       -
   8  A:1 B:1                2  A B      A B       -
(첫 token, 끝) A (1, 8), B (1, 8), C (5, 7), D (5, 7)
전체 8 step, 합 48, 최대 8, C 첫 token까지 38 token

budget  C의 chunk      step 수  ceil(L/(B-n))  C 첫 token  D 첫 token  최대
6       4 4 4 4 4      5        5              6           8           6
8       6 6 6 2        4        4              5           5           8
12      10 10          2        2              3           4           12
16      14 6           2        2              3           3           16
22      20             1        1              2           3           22
24      20             1        1              2           3           22
```

- budget 24는 `전체 8 step, 합 48, 최대 22, C 첫 token까지 28 token`이다.
- GPU 기록(24GB GPU 한 장, vLLM 0.34.0, Qwen3-0.6B, util 0.35, decode 요청 하나(출력 600 token) 옆에 7,680 token prompt를 세 번):

| budget | decode 간격 중앙값 | 가장 긴 간격 | 10 ms 넘는 간격 | 그 합 | 긴 prompt TTFT | KV cache |
|---|---|---|---|---|---|---|
| 512 | 2.49 ms | 26.39 ms | 30번 | 559 ms | 297 / 298 / 284 ms | 856 block |
| 8,192 | 2.51 ms | 211.42 ms | 2번 | 421 ms | 221 / 224 / 220 ms | 840 block |

- 세 번째 긴 prompt는 decode가 끝난 뒤 보내져 간격에는 두 번만 보인다.
- budget 512에서 같은 511 token 조각인데 간격이 11.8 ms에서 25.9 ms로 조각마다 약 1.1 ms씩 는다. 뒤 조각이 앞 조각의 KV를 더 읽기 때문이다.
- `uv run pytest`는 이 폴더의 테스트 26개가 모두 통과한다.

GPU 기록은 측정 환경 하나의 값이다. 같은 급의 GPU라도 driver, vLLM 판, attention backend에 따라 step 시간이 달라진다. 비교할 때는 같은 환경에서 budget만 바꾼 값끼리 본다.

## 더 읽기
- 블로그 글: 「긴 prompt를 잘라 넣으면 decode는 무엇을 얻을까?」, 「P/D 분리는 처리량을 늘리지 않는다: 그럼 언제 쓸까?」 ([blog.dorae222.com](https://blog.dorae222.com))
- Agrawal 외, "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve", OSDI 2024. https://arxiv.org/abs/2403.02310
- vLLM 스케줄러(v0.34.0): https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/scheduler.py
- vLLM 문서, chunked prefill과 budget 고르기: https://github.com/vllm-project/vllm/blob/v0.34.0/docs/configuration/optimization.md
