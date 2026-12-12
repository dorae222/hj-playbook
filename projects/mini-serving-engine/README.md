# mini-serving-engine

vLLM V1과 같은 구조의 작은 서빙 엔진을 여섯 단계로 키운다. step01은 요청 하나가 API server에서 model runner까지 지나는 step 루프만 둔다. step06에 이르면 token budget, KV cache block, 선점, block pool, block hash prefix cache, SGLang식 radix tree가 차례로 더해진다. 모델은 CPU에서 도는 가짜 모델이고 GPU가 필요 없다. 단계마다 블로그 글 한 편과 짝을 이루고, 글에 나온 숫자는 그 단계의 테스트가 assert로 지킨다.

## 목차

- [구조](#구조)
- [단계](#단계)
- [돌리기](#돌리기)
- [여섯 단계 비교](#여섯-단계-비교)
- [실제 코드와의 대응](#실제-코드와의-대응)
- [줄인 것](#줄인-것)

## 구조

요청 하나는 아래 순서로 지난다. 실제 vLLM은 API server와 engine core가 다른 프로세스이고 그 사이를 ZMQ로 잇는다. 여기서는 한 프로세스 안의 함수 호출로 잇는다.

```mermaid
flowchart LR
    client["요청<br/>prompt token id"] --> api["api_server.py<br/>AsyncLLM 자리"]
    api --> core["engine_core.py<br/>EngineCore.step"]
    core --> sched["scheduler.py<br/>token budget, 선점"]
    sched --> kvm["kv_cache_manager.py<br/>prefix 찾기, 자리 주기"]
    kvm --> pool["block_pool.py<br/>빈 block 줄, ref_cnt, hash 표"]
    kvm -.->|step06| radix["radix_cache.py<br/>radix tree, LRU leaf 지우기"]
    sched -->|SchedulerOutput| runner["model_runner.py<br/>execute_model, sample_tokens"]
    runner --> model["fake_model.py<br/>가짜 attention layer"]
    runner -->|ModelRunnerOutput| sched
    sched -->|EngineCoreOutputs| api
```

step 하나는 `schedule → execute_model → sample_tokens → update_from_output` 네 단계다. scheduler가 이번 step에 요청마다 몇 token을 계산할지 정하고, KV cache manager에게 그 token이 들어갈 자리를 받는다. model runner는 그 token을 계산해 요청마다 token 하나를 뽑고, scheduler가 그 결과로 요청의 상태를 고친다.

## 단계

각 단계 폴더는 앞 단계 폴더를 복사해 키운다. `diff -r step03-preemption step04-block-pool`처럼 이웃한 두 폴더를 비교하면 그 단계에서 더해진 것만 보인다. 테스트 수는 그 단계 폴더에서 `uv run pytest`를 돌렸을 때의 수이고, 앞 단계의 테스트를 모두 포함한다.

| 단계 | 더한 것 | 새 파일 | 테스트 | 짝이 되는 글 |
|---|---|---|---|---|
| [step01-engine-loop](step01-engine-loop/) | step 루프, token budget 안에서 prompt 나눠 계산(chunked prefill) | api_server, engine_core, scheduler, model_runner, fake_model, request, config, processes | 27 | vLLM에서 요청 하나는 어느 함수들을 지날까? (API server에서 model runner까지) |
| [step02-token-budget](step02-token-budget/) | running 요청 먼저, waiting은 도착 순서(FCFS), `max_num_seqs`, `long_prefill_token_threshold` | (scheduler 고침) | 51 | vLLM scheduler는 한 step에 token을 어떻게 나눌까? (scheduler.py의 schedule 읽기) |
| [step03-preemption](step03-preemption/) | KV cache를 block으로 나눠 주기, block이 모자라면 running 맨 뒤 요청을 선점하고 다시 계산 | kv_cache_manager | 77 | KV cache가 모자라면 scheduler는 누구를 내보낼까? (선점과 재계산) |
| [step04-block-pool](step04-block-pool/) | 빈 block 줄(free block queue), null block, ref_cnt, 돌려받는 순서와 eviction | block_pool | 110 | vLLM은 KV cache block을 어떻게 나눠 주고 돌려받을까? (kv_cache_manager와 block_pool) |
| [step05-prefix-cache](step05-prefix-cache/) | 부모 hash를 잇는 SHA-256 block hash, extra key, 앞 block부터 찾다가 멈추는 hit 판정 | kv_cache_utils, prefix_scenarios | 135 | prefix cache hit은 코드에서 어떻게 판정될까? (block hash) |
| [step06-radix-cache](step06-radix-cache/) | radix tree의 match, split, insert, 잠기지 않은 leaf부터 지우는 LRU eviction, page 크기 | radix_cache, radix_kv_cache_manager, radix_scenarios | 168 | SGLang의 radix tree는 prefix를 어떻게 찾고 지울까? (radix_cache.py 읽기) |

단계 폴더 하나에는 `README.md`(배우는 것부터 더 읽기까지 일곱 마디), `mini_engine/`, `tests/`, 실행한 채로 저장한 `walkthrough.ipynb`, `exercises.md`, `solutions/`가 있다.

## 돌리기

저장소 루트에서 의존성을 설치하고 전체 테스트를 돌린다.

```bash
uv sync                      # Python 3.12, CPU
make test                    # ruff check, ruff format --check, 여섯 단계의 pytest 568개
```

단계 하나는 그 폴더에서 돌린다. 패키지 이름이 단계마다 모두 `mini_engine`이므로, 그 폴더가 현재 폴더여야 그 단계의 코드가 import된다.

```bash
cd projects/mini-serving-engine/step03-preemption
uv run python -m mini_engine              # 글의 예제를 그대로 돌려 step마다의 상태를 찍는다
uv run pytest                             # 글의 숫자를 지키는 테스트
uv run python -m solutions.check          # exercises.md 답 확인
uv run jupyter lab walkthrough.ipynb      # 상태를 표와 그림으로 본다
```

`python -m mini_engine`이 받는 옵션은 단계마다 다르다. 각 단계 README의 '돌리기'에 적어 두었다.

## 여섯 단계 비교

[00-overview.ipynb](00-overview.ipynb)는 같은 요청 묶음을 여섯 단계의 엔진에 차례로 넣는다. 요청은 system prompt 18 token을 함께 쓰는 여섯 개다. 먼저 R1 하나를 보내 끝내고, 이어 R2~R6을 한꺼번에 보낸다. 출력은 요청마다 6 token, token budget은 step마다 32 token, block 크기는 4 token이다. KV cache가 넉넉할 때(block 64개)와 모자랄 때(block 16개)를 비교한다.

| 엔진 | KV cache 64 block: 계산한 token | 처음 hit | KV cache 16 block: 계산한 token | 선점 | 다시 계산한 token |
|---|---|---|---|---|---|
| step01, step02 | 184 | 0 | 184 | 0 | 0 |
| step03 | 184 | 0 | 216 | 1 | 32 |
| step04, step05, step06(hash, block 4) | 104 | 80 | 106 | 1 | 2 |
| step06(radix, page 1) | 94 | 90 | 107 | 1 | 13 |

- step01과 step02는 KV cache의 크기를 보지 않으므로 두 경우가 같다. token은 모두 184개를 계산한다.
- step03부터 block이 모자라면 선점한다. step03은 선점된 요청이 계산해 둔 32 token을 처음부터 다시 계산한다.
- step04부터는 R1이 끝나며 남긴 block을 R2~R6이 다시 쓴다. 꽉 찬 block만 hash가 있으므로 system prompt 18 token 가운데 16 token씩, 다섯 요청에서 80 token을 찾는다.
- step06의 radix tree는 page 1이라 18 token을 모두 찾아 90 token이다. 그 대신 KV cache가 모자라면 선점된 요청이 tree에 남긴 leaf가 통째로 지워져 13 token을 다시 계산한다.
- 출력 token은 어느 엔진, 어느 KV cache 크기에서나 같다. step05부터는 가짜 모델의 layer가 2개로 늘어 출력 자체는 step04까지와 다르다.

## 실제 코드와의 대응

링크는 모두 commit을 고정했다. vLLM은 [`47ef735`](https://github.com/vllm-project/vllm/tree/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1), SGLang은 [`9759145`](https://github.com/sgl-project/sglang/tree/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache)(2026-12-12)이다.

| 이 저장소 | 처음 나오는 단계 | 실제 코드 |
|---|---|---|
| `api_server.py` `ApiServer` | step01 | vLLM [`AsyncLLM.generate`](https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/engine/async_llm.py#L769), [OpenAI completions 처리](https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/entrypoints/openai/completion/serving.py) |
| `engine_core.py` `EngineCore.step` | step01 | vLLM [`EngineCore.step`](https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/engine/core.py#L713) |
| `scheduler.py` `Scheduler.schedule` | step01 | vLLM [`Scheduler.schedule`](https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/sched/scheduler.py#L748) |
| `scheduler.py` `Scheduler.update_from_output` | step01 | vLLM [`Scheduler.update_from_output`](https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/sched/scheduler.py#L2564) |
| `model_runner.py` `ModelRunner.execute_model`, `sample_tokens` | step01 | vLLM [`GPUModelRunner.execute_model`](https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/worker/gpu/model_runner.py#L1873), [`sample_tokens`](https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/worker/gpu/model_runner.py#L2305) |
| `request.py` `Request` | step01 | vLLM [`Request`](https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/request.py#L63) |
| `scheduler.py` `_allocate_or_preempt`, `_preempt_request` | step03 | vLLM [running 맨 뒤 요청 꺼내기](https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/sched/scheduler.py#L1012), [`Scheduler._preempt_request`](https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/sched/scheduler.py#L1985) |
| `kv_cache_manager.py` `get_computed_blocks`, `allocate_slots`, `free` | step03 | vLLM [`KVCacheManager.get_computed_blocks`](https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_manager.py#L315), [`allocate_slots`](https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_manager.py#L428), [`free`](https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_manager.py#L710) |
| `block_pool.py` `BlockPool` | step04 | vLLM [`BlockPool`](https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/block_pool.py#L107), [`get_new_blocks`](https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/block_pool.py#L702), [`touch`](https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/block_pool.py#L809), [`free_blocks`](https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/block_pool.py#L833) |
| `block_pool.py` `FreeKVCacheBlockQueue` | step04 | vLLM [`FreeKVCacheBlockQueue`](https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_utils.py#L248) |
| `kv_cache_utils.py` `hash_block_tokens` | step05 | vLLM [`hash_block_tokens`](https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_utils.py#L747), [`get_request_block_hasher`](https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_utils.py#L1013) |
| `kv_cache_manager.py` `find_longest_cache_hit` | step05 | vLLM [`FullAttentionManager.find_longest_cache_hit`](https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/single_type_kv_cache_manager.py#L899) |
| `radix_cache.py` `TreeNode` | step06 | SGLang [`TreeNode`](https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/radix_cache.py#L333) |
| `radix_cache.py` `match_prefix`, `_match_prefix_helper` | step06 | SGLang [`RadixCache.match_prefix`](https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/radix_cache.py#L450), [`_match_prefix_helper`](https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/radix_cache.py#L741) |
| `radix_cache.py` `_split_node` | step06 | SGLang [`_split_node`](https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/radix_cache.py#L767) |
| `radix_cache.py` `insert` | step06 | SGLang [`RadixCache.insert`](https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/radix_cache.py#L514), [`_insert_helper`](https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/radix_cache.py#L795) |
| `radix_cache.py` `evict` | step06 | SGLang [`RadixCache.evict`](https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/radix_cache.py#L642), [`LRUStrategy`](https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/evict_policy.py#L17) |
| `radix_cache.py` `inc_lock_ref`, `dec_lock_ref` | step06 | SGLang [`inc_lock_ref`·`dec_lock_ref`](https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/radix_cache.py#L672) |
| `radix_kv_cache_manager.py` `free`, `_insert_finished` | step06 | SGLang [`release_kv_cache`](https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/common.py#L441) |
| `radix_kv_cache_manager.py` 찾는 길이의 상한 | step06 | SGLang [`_compute_max_prefix_len`](https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/managers/req.py#L1233) |

## 줄인 것

실제 엔진과 다른 곳은 코드에 `# 실제: …` 주석으로 적어 두었다. 큰 것만 모으면 아래와 같다.

- 프로세스: 실제 vLLM은 API server와 engine core가 다른 프로세스이고 ZMQ로 잇는다. 여기서는 한 프로세스 안의 함수 호출이다.
- 모델: 실제 Qwen3-0.6B는 layer 28개, attention head 16개(KV head 8개), head 차원 128이고 GPU에서 bf16으로 돈다. 여기서는 layer 두 개(step04까지는 하나), head 하나, head 차원 16짜리 attention을 float32 numpy로 계산한다. 입력과 출력의 shape는 실제 모델과 같고, 같은 입력이면 출력이 같다. 그래서 prefix cache를 써도 출력이 바뀌지 않는다는 것을 확인할 수 있다.
- scheduler 정책: 실제 vLLM은 FCFS와 priority를 고를 수 있다. 여기서는 FCFS만 둔다. speculative decoding, LoRA, 구조화 출력, 여러 KV cache group은 다루지 않는다.
- radix tree: 실제 SGLang은 기본으로 Rust 구현의 `UnifiedRadixCache`를 쓰고, prefill을 마친 요청도 `cache_unfinished_req`로 tree에 넣는다. 여기서는 Python으로 쓴 `RadixCache`와 같은 동작만 두고, 끝났거나 선점된 요청만 tree에 넣는다. 그래서 같은 때에 들어온 요청끼리는 서로의 prefix를 찾지 못한다.
