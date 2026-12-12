# step05. prefix cache: hit은 block hash로 어떻게 판정될까

## 배우는 것
- block hash는 (부모 block hash, 이 block의 token, extra key)를 pickle해 SHA-256으로 줄인 32바이트라는 것. 첫 block의 부모 자리에는 `NONE_HASH`를 넣고, 꽉 찬 block에만 hash가 붙는다.
- hash가 같다는 것은 처음부터 그 block까지의 token과 extra key가 모두 같다는 뜻이라는 것. 그래서 token을 하나씩 맞춰 보지 않고 cache 표를 한 번 찾아 block을 고른다.
- hit 찾기는 앞 hash부터 표에서 찾다가 처음 없는 곳에서 멈춘다는 것. 찾는 길이의 상한은 token 수 - 1이고(마지막 token은 logits를 얻으려고 늘 다시 계산한다), 찾아볼 hash 수는 상한 // block 크기다.
- 모든 layer가 같은 attention을 쓰는 모델에서 hit은 언제나 block 크기의 배수라는 것. 341 token 공통 prefix는 block 64에서 320 token만 다시 쓰고 21 token은 요청마다 다시 계산한다.
- `PYTHONHASHSEED`를 따로 정하지 않으면 `NONE_HASH`는 고정 문자열 "vllm-none-hash"의 SHA-256이라는 것. `cache_salt`는 첫 block에, LoRA(이름과 경로)는 모든 block에 extra key로 들어간다.

## 준비
- 앞 단계: `step04-block-pool`. 빈 block 줄, hash 표, touch와 eviction을 안다고 본다.
- 실행 환경: [CPU]. 저장소 루트에서 `make setup`을 한 번 돌린다.
- 앞 단계와 달라진 것
  - `kv_cache_utils.py`(다시 씀): `sha256`(pickle 뒤 SHA-256), `NONE_HASH`와 `init_none_hash`, `hash_block_tokens`, extra key(`block_extra_keys`), 요청마다 새로 꽉 찬 block의 hash만 더 만드는 `get_request_block_hasher`. 비교용 `hash_tokens_only`(부모 hash를 뺀 hash)도 둔다.
  - `request.py`: `block_hashes`, `cache_salt`, `lora`를 들고 다닌다. `append_output_token_ids`가 출력 token을 붙이면서 새로 꽉 찬 block의 hash를 더한다. `get_max_cache_hit_length`(token 수 - 1).
  - `kv_cache_manager.py`: hit 찾기를 모듈 함수 `find_longest_cache_hit`으로 뺐고, hash마다 찾았는지를 `HitProbe`로 돌려준다(`probe_cache_hit`).
  - `config.py`: `EngineConfig.prefix_caching_hash_algo`(기본 "sha256", 비교용 "tokens_only").
  - `scheduler.py`, `engine_core.py`: 요청이 들어올 때 hash 함수를 붙이고, 출력 token을 `append_output_token_ids`로 붙인다.
  - `fake_model.py`: layer가 2개다(Key·Value 폭 32 = layer 16 × 2). layer 0의 Key는 token과 위치로만 정해지고 layer 1의 Key는 앞 문맥을 담는다. 부모 hash를 빼면 무엇이 틀리는지 보이려고 더했다.
  - `scenarios.py`: block pool 예제의 token id를 글과 같게 바꿨다(S1~S8 = 1001~1008, A의 질문 2001~2002, B의 질문 3001~3006).
  - `prefix_scenarios.py`(새 파일): 글의 hash 표, B의 hit 찾기, 길이와 block 크기 바꾸기, 실제 규모, 잘못 다시 쓰는 예.

## 돌리기
이 폴더에서 돌린다.

```bash
cd projects/mini-serving-engine/step05-prefix-cache
uv run python -m mini_engine                  # 요청마다 block hash, A와 C 뒤에 B가 찾는 것(hit 4)
uv run python -m mini_engine --no-c           # C가 없으면 B는 hash 둘을 찾는다(hit 8)
uv run python -m mini_engine --salt team-b    # salt를 붙인 B는 첫 hash부터 없다(hit 0)
uv run python -m mini_engine --pool           # 앞 단계의 block pool 표
uv run pytest                                 # 글의 숫자를 지키는 테스트
uv run jupyter lab walkthrough.ipynb          # hash를 직접 만들기, 상한, 부모 hash를 빼면, 실제 규모
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `mini_engine/kv_cache_utils.py` `sha256`, `NONE_HASH` | pickle 뒤 SHA-256, `PYTHONHASHSEED`가 없으면 고정 문자열로 정하는 시작 값 |
| 2 | `mini_engine/kv_cache_utils.py` `hash_block_tokens` | 부모가 없으면 `NONE_HASH`, (부모, token tuple, extra key)를 hash하는 한 줄 |
| 3 | `mini_engine/kv_cache_utils.py` `block_extra_keys` | LoRA는 모든 block에, `cache_salt`는 시작 위치 0에만 넣는 곳 |
| 4 | `mini_engine/kv_cache_utils.py` `get_request_block_hasher` | 이미 만든 hash 뒤부터, 꽉 찬 block만 이어 만드는 반복 |
| 5 | `mini_engine/request.py` `append_output_token_ids`, `get_max_cache_hit_length` | 출력이 붙으면 hash를 더하는 곳, 상한 token 수 - 1 |
| 6 | `mini_engine/kv_cache_manager.py` `find_longest_cache_hit` | `islice`로 상한 // block 크기만큼만 보고, 처음 없는 곳에서 `break` |
| 7 | `mini_engine/kv_cache_manager.py` `KVCacheManager._cache_full_blocks` | 이번 step에 꽉 차는 block에 요청의 hash를 붙이는 곳 |
| 8 | `mini_engine/prefix_scenarios.py` `wrong_reuse_demo` | 부모 hash를 빼면 앞 문맥이 다른 block을 찾아 layer 1의 KV가 틀리는 예 |

## 바꿔 보기
1. 찾는 길이의 상한: B의 앞 8 token(system prompt만)을 보내면 2번이 표에 남아 있어도 hit은 4다. 9 token이면 8이 된다. `prompt_length_sweep()`으로 확인하기 전에 손으로 먼저 답한다.
2. block 크기: `block_size_sweep()`에서 block 크기를 2, 4, 8로 바꾸면 system prompt만 보낸 8 token 요청의 hit은 6, 4, 0이다. block이 커질수록 왜 줄어드는가?
3. hash 방식: `EngineConfig(prefix_caching_hash_algo="tokens_only")`로 바꾸면 노트북 4절의 요청 E가 D의 block을 찾는다. 출력 token이 바뀌는 것을 보고, layer 0만 보면 왜 틀린 것이 드러나지 않는지 설명한다.

## 예상 결과
`uv run python -m mini_engine`의 출력.

```
NONE_HASH 066b1e89, block 하나에 token 4개
A: baa3d12f c7f36bf7
B: baa3d12f c7f36bf7 fc88f59d
D: 5a197c33 f0744c44
A, C가 끝난 뒤 B(cache_salt=None):
B token 14개, 찾는 길이의 상한 13, 찾아볼 hash 3개
hash 1 baa3d12f -> block 1
hash 2 c7f36bf7 -> 없음, 멈춤
hit token 4, 새로 계산할 token 10
```

- hash는 32바이트 가운데 앞 4바이트다. D의 둘째 block은 A의 2번과 token이 같지만 hash는 f0744c44로 다르다. 부모 hash부터 다르기 때문이다. token만 hash하면 둘 다 fba6b4b1이 된다.
- B는 hash 셋을 찾아볼 수 있지만, C가 2번을 가져가 둘째 hash에서 멈춘다. hit 4, 새로 계산할 token 10이다.
- `--no-c`: 셋째 hash fc88f59d에서 멈춰 hit 8, 새로 계산할 token 6이다. `--salt team-b`: 첫 hash가 6b955563이라 hit 0이다.
- B의 길이를 8~14로 바꾸면 hit은 4, 8, 8, 8, 8, 8, 8이다(A만 끝난 뒤).
- 실제 규모(질문 20 token): prefix 80은 block 16에서 80, block 64에서 64를 찾는다. prefix 341은 block 16에서 336, block 64에서 320을 찾는다. Qwen3-0.6B에서 block 64 하나의 KV는 7 MiB라 hit한 5 block은 35 MiB다. 같은 1,024 token prompt를 다시 보내도 block 64에서는 960 token까지만 hit한다.
- 부모 hash를 빼면(`tokens_only`) 요청 E가 D의 block을 찾아 hit이 4에서 8로 늘고, layer 1의 Key가 달라져 출력 token이 바뀐다.
- `uv run pytest`는 이 폴더의 테스트 135개가 모두 통과한다.

다음 단계 `step06-radix-cache`는 block으로 묶지 않고 token을 따라가며 같은 prefix를 찾는 구조(radix tree)를 만든다. block 64에서 남던 21 token도 다시 쓸 수 있는지를 본다.

## 더 읽기
- 블로그 글: 「prefix cache hit은 코드에서 어떻게 판정될까? (block hash)」 ([blog.dorae222.com](https://blog.dorae222.com))
- Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention", SOSP 2023: https://arxiv.org/abs/2309.06180
- vLLM 설계 문서 Automatic Prefix Caching: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/docs/design/prefix_caching.md
- vLLM PR #12621 Improve hash collision avoidance in prefix caching: https://github.com/vllm-project/vllm/pull/12621
- CPython gh-99540 Constant hash value for None: https://github.com/python/cpython/issues/99540
- vLLM 코드(commit 47ef735)
  - `DEFAULT_NONE_HASH_SEED`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_utils.py#L106
  - `init_none_hash`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_utils.py#L144
  - `generate_block_hash_extra_keys`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_utils.py#L677
  - `hash_block_tokens`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_utils.py#L747
  - `get_request_block_hasher`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/kv_cache_utils.py#L1013
  - `sha256`(pickle 뒤 SHA-256): https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/utils/hashing.py#L26
  - `Request.update_block_hashes`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/request.py#L307
  - `Request.get_max_cache_hit_length`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/request.py#L359
  - `FullAttentionManager.find_longest_cache_hit`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/single_type_kv_cache_manager.py#L899
  - cache 표 `cached_block_hash_to_block`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/block_pool.py#L156
  - `BlockPool.cache_full_blocks`: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1/core/block_pool.py#L216
  - hash 방식 `prefix_caching_hash_algo` 기본 sha256: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/config/cache.py#L276
  - 기본 block 크기 64: https://github.com/vllm-project/vllm/blob/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/config/cache.py#L188
