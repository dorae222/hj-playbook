# step04. block pool: KV cache block을 어떻게 나눠 주고 돌려받을까

## 배우는 것
- block pool은 빈 block을 한 줄(free block queue)로 세워 앞에서 꺼내 준다는 것. 0번은 null block이라 요청에게 주지 않는다.
- 끝난 요청의 block은 끝 block부터 거꾸로 넘기고, hash가 없으면 줄의 앞에, 있으면 줄의 뒤에 붙인다는 것. 돌려받은 block의 Key·Value와 hash는 지우지 않는다.
- 줄의 앞에서 꺼내므로 hash가 있는 block 가운데서는 오래전에 돌아온 block부터 나간다는 것(eviction). 같은 prefix 안에서는 끝 block이 먼저 나가, prefix의 앞 block이 가장 오래 남는다.
- 새 요청은 앞 block부터 hash를 찾다가 처음 없는 곳에서 멈추고(prefix cache hit), 찾은 block을 먼저 줄에서 뺀(touch) 뒤 나머지를 꺼낸다는 것.
- 실제 규모의 값: Qwen3-0.6B에서 token 하나의 KV는 114,688 byte(112 KiB), block 64 하나는 7 MiB다. KV cache 10 GiB에는 block 64가 1,462개(token 93,568개) 들어간다.

## 준비
- 앞 단계: `step03-preemption`. block 단위로 KV cache를 나눠 주고, 모자라면 running 맨 뒤 요청을 선점한다는 것을 안다고 본다.
- 실행 환경: [CPU]. 저장소 루트에서 `make setup`을 한 번 돌린다.
- 앞 단계와 달라진 것
  - `block_pool.py`(새 파일): `KVCacheBlock`(ref_cnt, block_hash), 양방향 연결 목록인 `FreeKVCacheBlockQueue`, `BlockPool`(null block, `get_new_blocks`, `touch`, `free_blocks`, `cache_full_blocks`, hash 표).
  - `kv_cache_utils.py`(새 파일): 부모 hash와 block token으로 만드는 block hash(`hash_block_tokens`, `block_hashes_for`).
  - `kv_cache_manager.py`(다시 씀): 빈 block id 목록 대신 `BlockPool`을 쓴다. `get_computed_blocks`로 hit을 찾고(찾는 길이는 token 수 - 1까지), `allocate_slots`는 hit block을 먼저 touch한 뒤 새 block을 꺼낸다. `free`는 끝 block부터 넘긴다. 실험용 손잡이 `free_tail_first`를 두었다.
  - `scheduler.py`: waiting 요청을 들이기 전에 hit을 찾아 계산을 마친 token 수를 hit 수에서 시작한다. `SchedulerOutput.prefix_hits`와 `SchedulerStats`의 hit 통계를 더했다.
  - `config.py`: `EngineConfig.enable_prefix_caching`(기본 켬), `ModelConfig.kv_bytes_per_block`, `num_blocks_in`, `max_position_embeddings`(40,960)를 더했다. `num_gpu_blocks`는 null block을 넣은 수다.
  - `engine_core.py`: `StepRecord`에 hit, 받은 block, 내보낸 block, 빈 block 줄(schedule 직후와 step 끝)을 기록한다.
  - `scenarios.py`: 요청마다 겹치지 않는 prompt(`distinct_prompt_ids`), 글의 block pool 예제(`run_pool_example`), block byte 표를 더했다. 앞 단계의 선점 예제는 null block 하나를 더해 같은 수의 block을 요청에게 준다.

## 돌리기
이 폴더에서 돌린다.

```bash
cd projects/mini-serving-engine/step04-block-pool
uv run python -m mini_engine                  # 글의 예제: block 8개에 A, C, B. B는 token 4개를 찾는다
uv run python -m mini_engine --order A B      # C가 없으면 B는 token 8개를 찾는다
uv run python -m mini_engine --head-first     # 앞 block부터 돌려주면 B는 하나도 찾지 못한다
uv run pytest                                 # 글의 숫자를 지키는 테스트
uv run jupyter lab walkthrough.ipynb          # 빈 block 줄 그림, 값 바꾸기, 선점 예제의 hit, 실제 규모
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `mini_engine/block_pool.py` `FreeKVCacheBlockQueue` | 가짜 머리·꼬리를 둔 양방향 연결 목록. `popleft_n`, `prepend_n`, `append_n`, 가운데에서 빼는 `remove` |
| 2 | `mini_engine/block_pool.py` `BlockPool.__init__` | block을 모두 만들고 0번을 null block으로 꺼내 두는 곳 |
| 3 | `mini_engine/block_pool.py` `BlockPool.get_new_blocks` | 줄의 앞에서 꺼내고, hash가 남은 block이면 hash 표에서 지우는(eviction) 곳 |
| 4 | `mini_engine/block_pool.py` `BlockPool.free_blocks` | ref_cnt가 0이 된 block을 hash 유무로 줄 앞(`prepend_n`)과 뒤(`append_n`)로 나누는 곳 |
| 5 | `mini_engine/kv_cache_utils.py` `hash_block_tokens` | 부모 hash와 이 block의 token으로 hash를 만드는 한 줄 |
| 6 | `mini_engine/kv_cache_manager.py` `KVCacheManager.get_computed_blocks` | 찾는 길이 token 수 - 1, 처음 없는 곳에서 멈추는 반복 |
| 7 | `mini_engine/kv_cache_manager.py` `KVCacheManager.allocate_slots` | hit block을 먼저 `touch`하고 그다음 새 block을 꺼내는 차례, 꽉 찬 block에 hash를 붙이는 곳 |
| 8 | `mini_engine/kv_cache_manager.py` `KVCacheManager.free` | block 목록을 뒤집어 넘기는 한 줄 |
| 9 | `mini_engine/scheduler.py` `Scheduler._schedule_waiting` | hit 수만큼 빼고 나머지 token만 계산하게 하는 곳 |

## 바꿔 보기
1. `--blocks`: 7~10으로 바꾸면 B는 token 몇 개를 찾을까? 먼저 "A 끝" 뒤의 줄에 빈 block이 몇 개 더 붙는지에서 시작해 손으로 풀어 본다.
2. `--c-len`: C의 길이를 16~28로 바꾸면 B의 hit은 어디서 바뀔까? token 수가 아니라 C가 쓰는 block 수를 센다.
3. `--head-first`: 앞 block부터 돌려주면 C가 내보내는 block과 B의 hit은 어떻게 달라질까? 2번에 hash가 남아도 B가 쓰지 못하는 까닭은?

## 예상 결과
`uv run python -m mini_engine`의 출력.

```
block 8개(0번은 null block), block 하나에 token 4개, prompt 길이 {'A': 10, 'B': 14, 'C': 22}
때 | 꺼낸 block | 내보낸 block | hit token | 빈 block 줄(앞부터)
처음 | - | - | 0 | 1,2,3,4,5,6,7
A 도착 | 1,2,3 | - | 0 | 4,5,6,7
A 끝 | - | - | 0 | 3,4,5,6,7,2,1
C 도착 | 3,4,5,6,7,2 | 2 | 0 | 1
C 끝 | - | - | 0 | 2,1,7,6,5,4,3
B 도착 | 2,7,6 | 7,6 | 4 | 5,4,3
B 끝 | - | - | 0 | 6,5,4,3,7,2,1
```

- A가 끝나면 끝 block부터 3, 2, 1 차례로 돌아와 hash 없는 3번은 줄 앞, hash 있는 2번과 1번은 줄 뒤에 선다. system prompt의 첫 block 1번이 줄의 맨 끝이다.
- C는 block 6개를 꺼내며 여섯째인 2번의 hash를 지운다. 1번은 남는다.
- B는 1번에서 token 4개를 찾고(hit), block 3개(2, 7, 6)를 더 꺼내 7과 6을 내보낸다. B의 block table은 [1, 2, 7, 6]이고 새로 계산할 token은 10개다.
- C가 없으면 B는 8 token을 찾고 6개만 계산한다. 앞 block부터 돌려주면 C가 1번을 가져가 B는 하나도 찾지 못하고 14개를 모두 계산한다.
- block 수(null block 포함)를 7, 8, 9, 10으로 바꾸면 B의 hit은 0, 4, 8, 8 token이다. C가 16~20 token이면 8, 21~24 token이면 4, 26·28 token이면 0이다.
- 앞 단계의 선점 예제(block 11개)는 D가 돌려준 block이 남아 있어 step 6에 token 4개를 찾고 1개만 계산한다(B1 C1 D1). block 10개는 그 block을 C가 가져가 앞 단계와 같다(B1 C1 D5).
- `uv run pytest`는 이 폴더의 테스트 110개가 모두 통과한다.

이 단계의 block hash는 Python 내장 `hash`로 (부모 hash, token tuple)을 묶은 값이다. 실제 vLLM은 hash 함수와 첫 block의 부모 자리 값, LoRA 같은 extra key를 따로 정한다. 다음 단계 `step05-prefix-cache`에서 이것을 실제 코드에 맞춘다.

## 더 읽기
- 블로그 글: 「vLLM은 KV cache block을 어떻게 나눠 주고 돌려받을까? (kv_cache_manager와 block_pool)」 ([blog.dorae222.com](https://blog.dorae222.com))
- Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention", SOSP 2023: https://arxiv.org/abs/2309.06180
- vLLM 설계 문서 Automatic Prefix Caching: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/docs/design/prefix_caching.md
- vLLM 코드(commit 47ef735)
  - `BlockPool`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/block_pool.py#L107
  - null block: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/block_pool.py#L168
  - `BlockPool.get_new_blocks`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/block_pool.py#L702
  - `BlockPool.touch`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/block_pool.py#L809
  - `BlockPool.free_blocks`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/block_pool.py#L833
  - `FreeKVCacheBlockQueue`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_utils.py#L248
  - `hash_block_tokens`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_utils.py#L747
  - `KVCacheManager.get_computed_blocks`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_manager.py#L315
  - `KVCacheManager.allocate_slots`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_manager.py#L428
  - `KVCacheManager.free`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_manager.py#L710
  - 끝 block부터 넘기는 곳(`SingleTypeKVCacheManager.free`): https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/single_type_kv_cache_manager.py#L743
  - `FullAttentionManager.find_longest_cache_hit`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/single_type_kv_cache_manager.py#L899
  - 기본 block 크기 64: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/config/cache.py#L188
  - prefix caching 기본 켬: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/config/cache.py#L274
