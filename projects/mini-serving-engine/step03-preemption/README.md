# step03. 선점과 재계산: KV cache가 모자라면 누구를 내보낼까

## 배우는 것
- KV cache는 token `block_size`개를 담는 block 단위로 요청 하나에게만 나눠 준다는 것. 빈 token 자리가 남아도 새 block이 필요한 요청이 빈 block보다 많으면 모자란다.
- running 요청이 block을 받지 못하면 scheduler(FCFS)가 running 목록에 가장 늦게 들어간 맨 뒤 요청을 선점한다는 것. 누가 곧 끝날지는 보지 않고, block을 원한 요청 자신이 나가기도 한다. 선점이 있던 step에는 waiting 요청을 받지 않는다.
- 선점된 요청은 block을 모두 돌려주고 계산을 마친 token 수가 0이 되어 waiting 맨 앞에 선다는 것. 돌려준 block을 다른 요청이 모두 가져갔다면, 다시 들어올 때 prompt와 출력을 합친 token 전체를 계산해야 한다.
- 실제 규모의 값: Qwen3-0.6B에서 prompt 16,384 + 출력 1,000 token인 요청 하나는 선점 한 번에 KV cache 1.86 GiB를 버리고, 재계산은 budget 2048에서 9 step이면 끝난다.

## 준비
- 앞 단계: `step02-token-budget`. budget을 running에 먼저, waiting에 도착 순서대로 나눈다는 것을 안다고 본다.
- 실행 환경: [CPU]. 저장소 루트에서 `make setup`을 한 번 돌린다.
- 앞 단계와 달라진 것
  - `kv_cache_manager.py`(새 파일): block을 나눠 주고(`allocate_slots`) 돌려받는다(`free`). 빈 block 줄과 요청마다 든 block id를 가진다.
  - `scheduler.py`: token을 주기 전에 block을 받는다. 받지 못하면 `_allocate_or_preempt`가 running 맨 뒤를 꺼내 `_preempt_request`로 선점한다. 선점이 있던 step에는 `_schedule_waiting`을 건너뛴다. waiting 요청은 prompt 전체가 들어갈 block이 있어야 받는다. 선점 통계 `SchedulerStats`를 더했다.
  - `request.py`: 상태 `PREEMPTED`와 `num_preemptions`, `max_num_computed_tokens`(재계산한 token을 세려고 둔 값)를 더했다.
  - `model_runner.py`: 요청마다 따로 두던 K/V 배열을 block 배열 하나(`kv_cache`, shape (2, block 수, block_size, 16))로 바꿨다. 위치를 block table로 칸에 옮기는 `slot_mapping`을 더했다.
  - `config.py`: `EngineConfig`에 `block_size`(기본 64), `num_gpu_blocks`를 더했다. `ModelConfig.kv_bytes`를 더했다.
  - `engine_core.py`: `StepRecord`에 선점, 빈 block 수, block table을 기록한다.
  - `scenarios.py`: block 10개짜리 예제와 block 지도, 재계산 step 수를 구하는 함수를 더했다.

## 돌리기
이 폴더에서 돌린다.

```bash
cd projects/mini-serving-engine/step03-preemption
uv run python -m mini_engine                # 글의 예제: block 10개, step 5에 C가 D를 내보낸다
uv run python -m mini_engine --blocks 12    # 선점이 없는 경우
uv run python -m mini_engine --blocks 8     # 한 step에 둘이 나가는 경우
uv run pytest                               # 글의 숫자를 지키는 테스트
uv run jupyter lab walkthrough.ipynb        # block 지도, 선점 비교, 실제 규모
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `mini_engine/kv_cache_manager.py` `KVCacheManager.allocate_slots` | 필요한 block 수 `ceil(계산을 마칠 token 수 / block_size) - 든 block 수`와, 모자라면 아무것도 바꾸지 않고 `None`을 돌려주는 곳 |
| 2 | `mini_engine/kv_cache_manager.py` `KVCacheManager.free` | 돌려받은 block이 빈 줄 앞에, 꼬리 block부터 서는 순서 |
| 3 | `mini_engine/scheduler.py` `Scheduler._allocate_or_preempt` | `self.running.pop()`으로 맨 뒤를 꺼내는 반복과, 꺼낸 요청이 자신이면 멈추는 곳 |
| 4 | `mini_engine/scheduler.py` `Scheduler._preempt_request` | block 반납, 계산을 마친 token 수 0, waiting 맨 앞에 세우기 |
| 5 | `mini_engine/scheduler.py` `Scheduler.schedule` | `if not plan.preemptions`일 때만 waiting을 보는 한 줄 |
| 6 | `mini_engine/scheduler.py` `Scheduler._schedule_waiting` | `full_sequence_must_fit=True`: prompt 전체가 들어갈 block이 있어야 받는다 |
| 7 | `mini_engine/model_runner.py` `slot_mapping`, `ModelRunner._forward_one` | 위치를 block id와 칸 번호로 바꿔 K/V를 모으고 적는 곳 |
| 8 | `mini_engine/scenarios.py` `recompute_chunks` | 실제 규모의 재계산을 같은 scheduler로 돌리는 방법 |

## 바꿔 보기
1. `--blocks`: 8~12로 바꾸면 step 5에 누가 누구를 내보낼까? step 4 뒤의 빈 block 수에서 시작해 먼저 손으로 풀어 본다.
2. `--steps 10`: block 10개에서 D가 한 번 더 선점되는 step은 언제이고, 이번에는 누가 block을 원했을까?
3. `scenarios.recompute_chunks(budget, num_decoding)`: budget과 decode 요청 수를 바꾸면 재계산 step 수는 어떻게 달라질까?

## 예상 결과
`uv run python -m mini_engine`의 출력.

```
block 10개(한 block에 token 4개), budget 8, A는 출력 6개에서 끝남
step | 나눔 | 선점(원한 요청→나간 요청) | block 지도 | 빈 block | KV token | waiting
   1 | A1 B1 C6 | - | ABABCC.... | 4 | 16 | D
   2 | A1 B1 C4 D2 | - | ABABCCCD.. | 2 | 24 | -
   3 | A1 B1 C1 D1 | - | ABABCCCD.. | 2 | 28 | -
   4 | A1 B1 C1 D1 | - | ABABCCCD.. | 2 | 32 | -
   5 | A1 B1 C1 | C→D | .B.BCCCC.B | 3 | 22 | D
   6 | B1 C1 D5 | - | .BDBCCCCDB | 1 | 29 | -
D의 출력 token이 나온 step: {1: 3, 2: 4, 3: 6}
선점 통계: SchedulerStats(num_preemptions=1, num_discarded_tokens=4, num_recomputed_tokens=4)
```

- step 5에 C가 block을 받지 못해 running 맨 뒤의 D가 나간다. 선점이 있었으므로 budget 5가 남아도 waiting의 D는 들어오지 않는다. A는 이 step에 끝나 block 3개를 돌려준다.
- step 6에 D는 prompt 3 + 출력 2 = 5 token을 다시 계산한다. 그 가운데 4개는 선점 전에 이미 계산했던 위치다. 셋째 출력 token은 선점이 없을 때(block 12개)의 step 5에서 step 6으로 늦춰진다.
- block 수마다 step 5의 선점: 8개 A→D, B→C / 9개 B→D, C→C / 10개 C→D / 11개 D→D / 12개 없음.
- 재계산 step 수(prompt 16,384 + 출력 1,000): budget 2048에서 decode 요청 0개면 9 step(마지막 1,000), 100개면 step당 1,948개씩 9 step(마지막 1,800), budget 8192에 100개면 3 step이다.
- `uv run pytest`는 이 폴더의 테스트 77개가 모두 통과한다.

이 단계에는 prefix caching이 없어 선점된 요청은 늘 처음부터 다시 계산한다. 실제 vLLM은 prefix caching이 기본으로 켜져 있어, 돌려받은 block이 다른 요청에게 넘어가지 않고 남아 있으면 그 block을 다시 쓴다. block 11개에서는 D가 돌려준 block 7번이 남아 있으므로, 다음 단계 `step04-block-pool`에서는 D가 step 6에 token 4개를 cache에서 찾고 1개만 계산한다.

## 더 읽기
- 블로그 글: 「KV cache가 모자라면 scheduler는 누구를 내보낼까? (선점과 재계산)」 ([blog.dorae222.com](https://blog.dorae222.com))
- vLLM 문서 Optimization and Tuning의 Preemption: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/docs/configuration/optimization.md
- vLLM 코드(commit 47ef735)
  - `Scheduler.schedule`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/sched/scheduler.py#L748
  - running 맨 뒤를 꺼내는 곳: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/sched/scheduler.py#L1012
  - 선점이 있으면 waiting을 보지 않는 곳: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/sched/scheduler.py#L1116
  - `Scheduler._preempt_request`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/sched/scheduler.py#L1985
  - `Scheduler._update_after_schedule`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/sched/scheduler.py#L2033
  - `Scheduler.update_from_output`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/sched/scheduler.py#L2564
  - `KVCacheManager.allocate_slots`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_manager.py#L428
  - `KVCacheManager.free`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_manager.py#L710
  - `BlockPool.free_blocks`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/block_pool.py#L833
