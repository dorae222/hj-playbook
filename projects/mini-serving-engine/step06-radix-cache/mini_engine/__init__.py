"""mini_engine step06: SGLang식 radix tree로 prefix를 찾고, 메모리가 모자라면 오래 쓰지 않은 leaf부터 지운다.

앞 단계(step05)의 vLLM은 꽉 찬 block마다 부모 hash를 이은 block hash를 만들어 hash 표에서 찾았다.
SGLang은 prefix를 찾을 때 block hash를 쓰지 않는다. 끝난 요청의 token 열을 KV 자리와 함께 radix tree에 남기고,
새 요청은 root에서부터 첫 token으로 자식을 골라 같은 token이 이어지는 데까지 내려간다. 갈라지는 곳이
node 중간이면 그 node를 둘로 나눈다. 자리가 모자라면 잠기지 않은 leaf를 LRU로 통째로 지운다.
이 단계에서는 scheduler가 두 방법 가운데 하나를 골라 쓰게 했다(`EngineConfig.prefix_cache`).

- api_server.py   문장 → token id → engine core → token id → 문장
- engine_core.py  step 하나 = schedule → execute_model → sample → update. 기록을 manager의 함수로 읽게 고쳤다
- scheduler.py    token budget을 나누고, block이 모자라면 선점한다. prefix_cache로 manager를 고른다(이 단계에서 고친 곳)
- kv_cache_manager.py vLLM식: 앞 hash부터 찾다가 처음 없는 곳에서 멈추는 hit 찾기, block 꺼내 주기와 돌려받기
- radix_cache.py  SGLang식 radix tree: 찾기와 node 나누기, 넣기, LRU leaf 지우기, lock_ref(이 단계에서 더한 파일)
- radix_kv_cache_manager.py radix tree를 scheduler에 끼우는 manager. 끝난 요청을 tree에 넣고 잠금을 푼다(더한 파일)
- radix_scenarios.py 글의 radix tree 예제(요청 A, B, C, D, E, 순서 바꾸기, 잠금, 상한, 실제 규모)(더한 파일)
- block_pool.py   빈 block 줄, hash 표, null block, touch와 eviction
- kv_cache_utils.py 부모 hash를 넣은 SHA-256 block hash, NONE_HASH, extra key
- model_runner.py block(page) 배열 하나에 Key·Value를 적고 모아 가짜 모델을 돌린다
- request.py      요청 하나의 상태. block_hashes, cache_salt, LoRA
- config.py       모델 크기, 기본 token budget과 max_num_seqs, block 크기와 block 수, prefix caching 방법
- processes.py    `vllm serve` 옵션에 따라 생기는 프로세스 수
- scenarios.py    앞 단계들의 예제(block pool, 선점, token budget)를 돌리는 함수
- prefix_scenarios.py 앞 단계의 block hash 예제(요청 A, B, D, hit 찾기, 길이와 block 크기 바꾸기)
- fake_model.py   layer 2개짜리 가짜 모델과, token 수만 셀 때 쓰는 NullModel

짝이 되는 실제 코드: vLLM, commit 47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b
https://github.com/vllm-project/vllm/tree/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1
SGLang, commit 9759145300115c5da65c24d0e8b9f43afbf5c413
https://github.com/sgl-project/sglang/tree/9759145300115c5da65c24d0e8b9f43afbf5c413/python/sglang/srt/mem_cache

실제 vLLM과 SGLang은 API server와 engine core(SGLang은 scheduler)가 다른 프로세스이고 GPU에서 진짜 모델을 돌린다.
여기서는 한 프로세스 안의 함수 호출로 잇고, 모델은 numpy로 만든 가짜 모델을 쓴다.
"""

from mini_engine.api_server import ApiServer, ToyTokenizer
from mini_engine.config import EngineConfig, ModelConfig
from mini_engine.engine_core import EngineCore, StepRecord
from mini_engine.request import Request, RequestStatus

__all__ = [
    "ApiServer",
    "EngineConfig",
    "EngineCore",
    "ModelConfig",
    "Request",
    "RequestStatus",
    "StepRecord",
    "ToyTokenizer",
]
