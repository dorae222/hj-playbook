# step02. token budget: running 요청에 먼저, waiting 요청에 도착 순서대로

## 배우는 것
- scheduler가 한 step의 token budget을 running 요청에게 목록 순서대로 먼저 주고, 남은 몫을 waiting 요청에게 도착 순서(FCFS)대로 준다는 것.
- scheduler에는 prefill과 decode의 구분이 없다는 것. 같은 뺄셈(쌓인 token 수 - 계산을 마친 수)이 decode에는 1, prefill에는 남은 prompt 길이가 된다.
- 손잡이 셋(`enable_chunked_prefill`, `long_prefill_token_threshold`, `max_num_seqs`)이 나눔을 어떻게 바꾸는지와, `vllm serve`의 기본 budget이 GPU 메모리에 따라 2048, 8192, 16384 가운데 하나로 정해진다는 것.

## 준비
- 앞 단계: `step01-engine-loop`. step 하나가 네 함수로 이뤄진다는 것과 `min(…)` 규칙을 안다고 본다.
- 실행 환경: [CPU]. 저장소 루트에서 `make setup`을 한 번 돌린다.
- 앞 단계와 달라진 것
  - `scheduler.py`: `schedule()`을 `_schedule_running`과 `_schedule_waiting`으로 나눴다. 손잡이 셋과 `effective_long_prefill_threshold()`를 더했다.
  - `config.py`: `EngineConfig`에 `max_num_seqs`, `enable_chunked_prefill`, `long_prefill_token_threshold`, `run_model`을 더했다. `default_max_num_seqs`를 더했다.
  - `fake_model.py`: 계산을 건너뛰는 `NullModel`을 더했다. 16,384 token 같은 실제 규모를 빠르게 돌릴 때 쓴다.
  - `scenarios.py`: 글의 예제(budget 8에 요청 넷)와 16,384 token 예제를 만드는 함수를 더했다.

## 돌리기
이 폴더에서 돌린다.

```bash
cd projects/mini-serving-engine/step02-token-budget
uv run python -m mini_engine                       # 글의 예제: budget 8, A B C D, 4 step
uv run python -m mini_engine --no-chunked-prefill  # C에서 waiting 반복이 멈추는 모습
uv run python -m mini_engine --threshold 4         # D가 C보다 먼저 첫 token을 내는 모습
uv run pytest                                      # 글의 숫자를 지키는 테스트
uv run jupyter lab walkthrough.ipynb               # step마다의 나눔과 손잡이 비교
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `mini_engine/scheduler.py` `Scheduler.schedule` | running을 먼저, waiting을 나중에 보는 두 줄 |
| 2 | `mini_engine/scheduler.py` `Scheduler._schedule_running` | running 요청은 chunked prefill 설정과 상관없이 남은 budget에 맞춰 자르는 곳 |
| 3 | `mini_engine/scheduler.py` `Scheduler._schedule_waiting` | `max_num_seqs`에서 멈추기, chunked prefill을 끄면 멈추기, running 맨 뒤에 붙이기 |
| 4 | `mini_engine/scheduler.py` `_StepPlan.capped`, `Scheduler.effective_long_prefill_threshold` | 상한을 쓰는 조건(chunked prefill 켬, 요청 둘 이상) |
| 5 | `mini_engine/config.py` `default_token_budget`, `default_max_num_seqs` | GPU 메모리로 기본값을 고르는 경계 160GiB, 70GiB와 A100 예외 |
| 6 | `mini_engine/scenarios.py` `make_example_core`, `long_prompt_chunks` | 글의 처음 상태를 만드는 방법(준비 step을 기록에서 지운다) |

## 바꿔 보기
1. `--budget`: 4, 6, 8, 12, 16으로 바꾸면 C와 D의 첫 token step은 어떻게 달라질까?
2. `--threshold`: 1~10으로 바꾸면 D가 C보다 먼저 첫 token을 내는 구간은 어디일까?
3. `--no-chunked-prefill`과 `--budget`을 함께 바꾸면, step 1에 C가 처음 들어가는 budget은 얼마일까?

## 예상 결과
`uv run python -m mini_engine`의 출력.

```
budget 8, chunked prefill True, threshold 0
처음: running A, B(decode 중) / waiting C(prompt 10), D(prompt 3)
step | 나눔 | 합 | 남은 budget | 첫 token | KV에 든 token | waiting
   1 | {'A': 1, 'B': 1, 'C': 6} | 8 | 0 | - | 16 | D
   2 | {'A': 1, 'B': 1, 'C': 4, 'D': 2} | 8 | 0 | C | 24 | -
   3 | {'A': 1, 'B': 1, 'C': 1, 'D': 1} | 4 | 4 | D | 28 | -
   4 | {'A': 1, 'B': 1, 'C': 1, 'D': 1} | 4 | 4 | - | 32 | -
```

- `--no-chunked-prefill`이면 step 1이 `{'A': 1, 'B': 1}`이고 budget 6이 남는다. waiting은 C, D 그대로다.
- `--threshold 4`이면 step 1이 `{'A': 1, 'B': 1, 'C': 4, 'D': 2}`이고 D가 step 2, C가 step 3에 첫 token을 낸다.
- 16,384 token prompt는 budget 2048에서 혼자면 8 step, decode 요청 100개와 함께면 9 step(마지막 800)이다. budget 8192면 2 step이다.
- `uv run pytest`는 이 폴더의 테스트 51개가 모두 통과한다.

## 더 읽기
- 블로그 글: 「vLLM scheduler는 한 step에 token을 어떻게 나눌까? (scheduler.py의 schedule 읽기)」 ([blog.dorae222.com](https://blog.dorae222.com))
- vLLM 문서 Optimization and Tuning의 Chunked Prefill: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/docs/configuration/optimization.md
- vLLM 코드(commit 47ef735)
  - `Scheduler.schedule`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/sched/scheduler.py#L748
  - running 반복: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/sched/scheduler.py#L821
  - waiting 반복: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/sched/scheduler.py#L1116
  - chunked prefill을 끈 경우의 멈춤: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/sched/scheduler.py#L1462
  - `Scheduler._effective_long_prefill_threshold`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/sched/scheduler.py#L3441
  - `Scheduler._update_after_schedule`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/sched/scheduler.py#L2033
  - 기본값 `EngineArgs.get_batch_defaults`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/engine/arg_utils.py#L3042
