# step06. radix cache: SGLang의 radix tree는 prefix를 어떻게 찾고 지울까

## 배우는 것
- SGLang은 prefix를 찾을 때 block hash를 쓰지 않는다는 것. 끝난 요청의 token 열을 KV 자리 번호와 함께 radix tree에 남기고, 새 요청은 root에서 첫 token으로 자식을 골라 같은 token이 이어지는 데까지 내려간다.
- 자식 중간에서 갈라지면 그 node를 둘로 나누고(node 나누기) 멈춘다는 것. KV를 새로 만들지 않고 자리 번호 목록만 자른다. 지나온 node의 자리 번호를 이어 붙인 것이 hit이다.
- 찾는 길이의 상한은 vLLM과 같이 token 수 - 1이고, page 크기의 배수로 내려 맞춘다는 것. SGLang은 page 크기를 따로 정하지 않으면 1을 쓴다. 그래서 341 token 공통 prefix를 모두 다시 쓴다(vLLM block 64는 320 token).
- 메모리가 모자라면 잠기지 않은 leaf 가운데 가장 오래 쓰지 않은 것부터 통째로 지운다는 것(LRU). 공통 부분은 그 아래 가지가 모두 지워져 leaf가 된 뒤에야 후보가 된다.
- 실행 중인 요청은 hit한 node부터 root까지 `lock_ref`를 올려 자기 KV를 지키고, tree가 무엇을 남기는지는 요청이 오는 차례에 달려 있다는 것.

## 준비
- 앞 단계: `step05-prefix-cache`. block hash와 hit 찾기, 찾는 길이의 상한을 안다고 본다.
- 실행 환경: [CPU]. 저장소 루트에서 `make setup`을 한 번 돌린다.
- 앞 단계와 달라진 것
  - `radix_cache.py`(새 파일): `RadixCache`(찾기 `match_prefix`, node 나누기 `_split_node`, 넣기 `insert`, LRU leaf 지우기 `evict`, `inc_lock_ref`·`dec_lock_ref`)와 KV 자리를 page 단위로 나눠 주는 `SlotAllocator`.
  - `radix_kv_cache_manager.py`(새 파일): tree를 scheduler에 끼우는 `RadixKVCacheManager`. 앞 단계 `KVCacheManager`와 같은 함수(`get_computed_blocks`, `allocate_slots`, `free`)를 가진다. 요청이 hit한 node를 잠그고, 끝나거나 선점되면 계산한 token을 tree에 넣고 잠금을 푼다. `cache_salt`와 LoRA는 extra key로 자식 key에 묶는다.
  - `radix_scenarios.py`(새 파일): 글의 예제(요청 A, B, C, D, E, 순서 바꾸기, 잠금, 상한, 실제 규모).
  - `config.py`: `EngineConfig.prefix_cache`(기본 `"hash"`, SGLang식은 `"radix"`).
  - `scheduler.py`: `prefix_cache`에 따라 manager를 고른다. 나머지 scheduling은 그대로다.
  - `engine_core.py`, `kv_cache_manager.py`: step 기록이 지운 block과 빈 block을 manager의 `evicted_block_ids`, `free_block_ids()`로 읽는다.
  - `__main__.py`: 글의 radix tree 예제를 찍는다. 앞 단계의 hash 예제는 `--hash`로 옮겼다.

## 돌리기
이 폴더에서 돌린다.

```bash
cd projects/mini-serving-engine/step06-radix-cache
uv run python -m mini_engine                  # 요청 A, B, C, E를 차례로(KV cache 자리 30 token, page 1)
uv run python -m mini_engine --order ACB      # 순서만 바꾸면 B의 hit이 0이 된다
uv run python -m mini_engine --lock           # 실행 중인 B가 잠근 node는 지우지 못한다
uv run python -m mini_engine --bound          # 같은 B를 다시 보내도 13 token만 hit한다
uv run python -m mini_engine --real           # Qwen3-0.6B 크기에서 page 크기마다의 hit
uv run pytest                                 # 글의 숫자를 지키는 테스트
uv run jupyter lab walkthrough.ipynb          # tree를 직접 다루기, 지우기, 잠금, vLLM과 비교, page 크기
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `mini_engine/radix_cache.py` `TreeNode`, `child_key` | node가 담는 것(key, value, children, lock_ref, 마지막 사용 시각), 자식을 고르는 key(첫 token 또는 첫 page, extra key) |
| 2 | `mini_engine/radix_cache.py` `RadixCache.match_prefix`, `_match_prefix_helper` | page 크기로 내려 맞추고, 첫 token으로 자식을 골라 내려가다 갈라지면 나누고 멈추는 반복 |
| 3 | `mini_engine/radix_cache.py` `RadixCache._split_node` | 앞쪽 node를 새로 만들어 위에 끼우고 value를 자르는 곳, 잠금을 물려받는 곳 |
| 4 | `mini_engine/radix_cache.py` `RadixCache.insert` | 이미 있던 앞 길이를 돌려주고, 남은 token을 새 leaf 하나로 붙이는 곳 |
| 5 | `mini_engine/radix_cache.py` `RadixCache.evict`, `evictable_leaves` | (마지막 사용 시각) heap에서 leaf를 꺼내 통째로 지우고, 부모가 leaf가 되면 후보에 넣는 곳 |
| 6 | `mini_engine/radix_cache.py` `inc_lock_ref`, `dec_lock_ref` | root까지 올라가며 지울 수 있는 크기와 잠긴 크기를 옮기는 곳 |
| 7 | `mini_engine/radix_kv_cache_manager.py` `allocate_slots`, `free` | hit한 node를 먼저 잠그고 모자란 만큼 지우는 곳, 끝난 요청을 tree에 넣고 중복 자리를 돌려주는 곳 |
| 8 | `mini_engine/radix_scenarios.py` `order_traces`, `lock_demo` | 글의 예제를 엔진으로 돌리는 순서 |

## 바꿔 보기
1. 요청 차례: `order_traces("ABEC")`와 `order_traces("ACE")`의 hit을 먼저 손으로 답한다. E가 C 앞에 오면 8, C 뒤에 오면(A, C, E) 0이다. 왜 그런가?
2. page 크기: `make_radix_core(32, page_size=4)`에 A, B, E를 보내면 B와 E의 hit은 8이다. 그런데 A가 끝난 tree에는 A1, A2가 없다. 왜 그런가?
3. 지우기 우선순위: `RadixCache.evict`의 heap 우선순위를 마지막 사용 시각 대신 leaf의 token 수(큰 것부터)로 바꿔 보고, A, B, C, E 차례에서 C가 무엇을 지우는지, E의 hit이 어떻게 되는지 본다.

## 예상 결과
`uv run python -m mini_engine`의 출력.

```
== 순서 A, B, C, E (KV cache 자리 30 token, page 크기 1) ==
A 도착: token 10개, 찾는 길이의 상한 9
  hit 0 token, 새로 계산 10 token, 빈자리 30
  A 끝, tree에 든 token 10개, 빈자리 20
    [S1~A2] 10 token, leaf
B 도착: token 14개, 찾는 길이의 상한 13
    나눔: [S1~A2] -> [S1~S8] 아래 [A1 A2]
  hit 8 token, 새로 계산 6 token, 빈자리 20
  B 끝, tree에 든 token 16개, 빈자리 14
    [S1~S8] 8 token
      [A1 A2] 2 token, leaf
      [B1~B6] 6 token, leaf
D 찾기만: 첫 token X1, root의 자식 첫 token ['S1'] -> hit 0
C 도착: token 22개, 찾는 길이의 상한 21
  hit 0 token, 새로 계산 22 token, 빈자리 14
  자리 8개가 모자라 지운다
    지움: leaf [A1 A2] 2 token (마지막 사용 시각 5)
    지움: leaf [B1~B6] 6 token (마지막 사용 시각 8)
  지운 token 8개, 빈자리 22
  C 끝, tree에 든 token 30개, 빈자리 0
    [S1~S8] 8 token, leaf
    [C1~C22] 22 token, leaf
E 도착: token 11개, 찾는 길이의 상한 10
  hit 8 token, 새로 계산 3 token, 빈자리 0
  자리 3개가 모자라 지운다
    지움: leaf [C1~C22] 22 token (마지막 사용 시각 11)
  지운 token 22개, 빈자리 22
  E 끝, tree에 든 token 11개, 빈자리 19
    [S1~S8] 8 token
      [E1 E2 E3] 3 token, leaf
```

- B는 A의 node를 system prompt 끝에서 나누고 8 token을 hit한다. B가 끝나면 tree에 16 token이 있고 system prompt의 KV는 A와 B가 한 벌을 같이 쓴다.
- D는 root에 X1로 시작하는 자식이 없어 hit 0이다.
- C를 위해 A의 끝 2 token, B의 끝 6 token 차례로 지운다. system prompt node는 leaf가 됐어도 남아, E가 8 token을 hit한다. E가 잠근 system prompt 대신 C의 22 token이 통째로 지워진다.
- 마지막 사용 시각은 이 cache가 센 정수다. 실제 SGLang은 `time.monotonic()`을 쓴다. 테스트는 지우는 순서만 본다.
- `--order ACB`: C를 위해 2 token만 모자라도 A의 10 token leaf가 통째로 지워지고, B는 hit 0이다.
- `--lock`: 실행 중인 B가 [S1~S8]을 잠가(`lock_ref` 1) 5 token을 지우라고 해도 [A1 A2] 2 token만 지운다.
- `--bound`: tree에 B가 통째로 있어도 상한 13이라 [B1~B6]을 [B1~B5]와 [B6]으로 나누고 13 token만 hit한다.
- `--real`(질문 20 token): prefix 341은 page 1, 4, 16, 64에서 341, 340, 336, 320을 hit한다. page 64에서 다시 계산하는 21 token은 Qwen3-0.6B(token 하나 112 KiB)로 2.3 MiB다. 같은 1,024 token prompt를 다시 보내면 page 1은 1,023, page 64는 960이다.
- `uv run pytest`는 이 폴더의 테스트 168개가 모두 통과한다.

이 단계까지 scheduler는 도착한 차례대로 요청을 꺼냈다. A, C, B 예제처럼 tree가 무엇을 남기는지는 요청 차례에 달려 있으므로, 기다리는 요청을 꺼내는 차례가 hit을 바꾼다.

## 더 읽기
- 블로그 글: 「SGLang의 radix tree는 prefix를 어떻게 찾고 지울까? (radix_cache.py 읽기)」 ([blog.dorae222.com](https://blog.dorae222.com))
- Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs", NeurIPS 2024: https://arxiv.org/abs/2312.07104
- Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention", SOSP 2023: https://arxiv.org/abs/2309.06180
- Qwen3-0.6B config: https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json
- SGLang 코드(commit 9759145)
  - `RadixKey.child_key_at`(자식 key, extra key 묶기): https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/radix_cache.py#L285
  - `TreeNode`: https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/radix_cache.py#L333
  - root의 `lock_ref = 1`: https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/radix_cache.py#L434
  - `RadixCache.match_prefix`: https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/radix_cache.py#L450
  - `RadixCache.insert`: https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/radix_cache.py#L514
  - `RadixCache._insert_cache`(중복 자리 돌려주기): https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/radix_cache.py#L536
  - `RadixCache.evict`: https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/radix_cache.py#L642
  - `inc_lock_ref`, `dec_lock_ref`: https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/radix_cache.py#L672
  - `_match_prefix_helper`: https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/radix_cache.py#L741
  - `_split_node`: https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/radix_cache.py#L767
  - `LRUStrategy`: https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/evict_policy.py#L17
  - `release_kv_cache`(끝난 요청을 tree에 넣고 잠금 풀기): https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/common.py#L441
  - `Req._compute_max_prefix_len`(상한 `input_len - 1`): https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/managers/req.py#L1233
  - page 크기 기본값 1: https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/arg_groups/overrides.py#L1752
  - 기본 cache `UnifiedRadixCache`: https://github.com/sgl-project/sglang/blob/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache/registry.py#L154
