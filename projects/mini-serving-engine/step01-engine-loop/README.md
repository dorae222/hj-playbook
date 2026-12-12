# step01. engine loop: 요청 하나가 step을 지나 token 하나가 나오기까지

## 배우는 것
- engine core의 step 하나가 schedule → execute_model → sample_tokens → update_from_output 네 함수로 이뤄진다는 것.
- scheduler의 규칙 `min(쌓인 token 수 - 계산을 마친 token 수, 남은 token budget)` 하나로 prompt를 나눠 계산하고(chunked prefill), 마지막 조각에서 첫 token이 나온다는 것.
- prompt token id는 첫 step에만 넘어가고, logits는 마지막 위치 한 행에서만 만든다는 것.

## 준비
- 앞 단계: 없음. 이 프로젝트의 첫 단계다.
- 실행 환경: [CPU]. 저장소 루트에서 `make setup`을 한 번 돌린다.
- 앞 단계와 달라진 것: 첫 단계라 패키지 전체가 새로 생겼다.

## 돌리기
이 폴더에서 돌린다.

```bash
cd projects/mini-serving-engine/step01-engine-loop
uv run python -m mini_engine                                 # 글의 예제: prompt 5 token, max_tokens 3
uv run python -m mini_engine --prompt-len 5000 --budget 2048 # prompt를 세 조각으로 나눈다
uv run pytest                                                # 글의 숫자를 지키는 테스트
uv run jupyter lab walkthrough.ipynb                         # step을 하나씩 멈춰 보는 노트북
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `mini_engine/request.py` `Request` | 요청이 들고 다니는 값 셋: 쌓인 token, 계산을 마친 token 수, 상태 |
| 2 | `mini_engine/scheduler.py` `Scheduler.schedule` | `min(…)` 한 줄과, 모델을 돌리기 전에 `num_computed_tokens`를 올려 두는 까닭 |
| 3 | `mini_engine/scheduler.py` `NewRequestData`, `CachedRequestData` | prompt token id가 첫 step에만 실리는 모습 |
| 4 | `mini_engine/model_runner.py` `ModelRunner.execute_model` | 요청마다의 위치를 이어 붙여 입력 행을 만들고 KV cache를 적는 곳 |
| 5 | `mini_engine/model_runner.py` `ModelRunner.sample_tokens` | prompt를 끝까지 계산한 요청의 마지막 행만 logits로 보내는 곳 |
| 6 | `mini_engine/engine_core.py` `EngineCore.step` | 네 함수를 부르는 순서 |
| 7 | `mini_engine/api_server.py` `ApiServer.generate` | tokenize와 detokenize가 engine core 밖에 있는 모습 |
| 8 | `mini_engine/fake_model.py` `FakeModel.forward` | (참고) attention이 앞 위치의 KV를 모두 읽는 가짜 모델 |

## 바꿔 보기
1. `--budget`: 5000 token prompt에서 budget을 512, 2048, 8192로 바꾸면 첫 token은 몇 번째 step에 나올까?
2. `--prompt-len`: budget 2048에서 prompt를 2048과 2049로 두면 step 수가 왜 하나 차이 날까?
3. `--max-tokens`: 출력 token을 10개로 늘리면 step은 몇 개 늘어날까? prompt 길이와 상관이 있을까?

## 예상 결과
`uv run python -m mini_engine`의 출력 앞부분(나온 token id는 가짜 모델의 값이라 뜻이 없다).

```
step | num_scheduled_tokens | 위치 | 넘긴 prompt id | hidden | logits | 나온 token
   1 | {'req-0': 5} | 0~4 | 5 | [5, 1024] | [1, 151936] | [64246]
   2 | {'req-0': 1} | 5~5 | 0 | [1, 1024] | [1, 151936] | [64246]
   3 | {'req-0': 1} | 6~6 | 0 | [1, 1024] | [1, 151936] | [64246]
step 수 3, 첫 token이 나온 step 1
```

`--prompt-len 5000 --budget 2048`이면 step별 계산 token 수가 2048, 2048, 904, 1, 1이고 첫 token은 step 3에 나온다.
`uv run pytest`는 27개 테스트가 모두 통과한다.

## 더 읽기
- 블로그 글: 「vLLM에서 요청 하나는 어느 함수들을 지날까? (API server에서 model runner까지)」 ([blog.dorae222.com](https://blog.dorae222.com))
- vLLM 문서 Architecture Overview: https://docs.vllm.ai/en/latest/design/arch_overview.html
- vLLM 코드(commit 47ef735)
  - `EngineCore.step`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/engine/core.py#L713
  - `Scheduler.schedule`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/sched/scheduler.py#L748
  - `Scheduler._update_after_schedule`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/sched/scheduler.py#L2033
  - `GPUModelRunner.execute_model`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/worker/gpu/model_runner.py#L1873
  - `GPUModelRunner.sample_tokens`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/worker/gpu/model_runner.py#L2305
  - `AsyncLLM.generate`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/engine/async_llm.py#L769
  - 기본 token budget `EngineArgs.get_batch_defaults`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/engine/arg_utils.py#L3042
- 글은 vLLM v0.35.0(commit 4cc0dd4)을 읽었다. 위 함수들은 commit 47ef735에도 같은 이름으로 있다.
