"""mini_engine step05: prefix cache hit을 block hash로 판정한다.

앞 단계(step04)는 block pool의 빈 block 줄과 hash 표를 만들었다. 이 단계에서는 그 hash를 실제 vLLM처럼 만든다.
block hash는 (부모 block hash, 이 block의 token, extra key)를 pickle해 SHA-256으로 줄인 32바이트다.
첫 block의 부모 자리에는 NONE_HASH를 넣는다. 그래서 같은 token이라도 앞 block이 다르면 hash가 다르다.
요청은 꽉 찬 block의 hash를 들고 다니고(block_hashes), 출력 token이 붙을 때마다 새로 찬 block의 hash를 더한다.
hit은 앞 hash부터 하나씩 표에서 찾다가 처음 없는 곳에서 멈춘다. 찾는 길이의 상한은 token 수 - 1이다.

- api_server.py   문장 → token id → engine core → token id → 문장
- engine_core.py  step 하나 = schedule → execute_model → sample → update
- scheduler.py    token budget을 나누고, block이 모자라면 선점한다. 출력 token을 붙일 때 block hash도 늘린다(이 단계에서 고친 곳)
- kv_cache_manager.py 앞 hash부터 찾다가 처음 없는 곳에서 멈추는 hit 찾기(이 단계에서 고친 곳), block 꺼내 주기와 돌려받기
- block_pool.py   빈 block 줄, hash 표, null block, touch와 eviction
- kv_cache_utils.py 부모 hash를 넣은 SHA-256 block hash, NONE_HASH, extra key(이 단계에서 다시 쓴 파일)
- model_runner.py block 배열 하나에 Key·Value를 적고 모아 가짜 모델을 돌린다
- request.py      요청 하나의 상태. 이 단계에서 block_hashes, cache_salt, LoRA를 더했다
- config.py       모델 크기, 기본 token budget과 max_num_seqs, block 크기와 block 수, prefix caching
- processes.py    `vllm serve` 옵션에 따라 생기는 프로세스 수
- scenarios.py    앞 단계들의 예제(block pool, 선점, token budget)를 돌리는 함수
- prefix_scenarios.py 글의 block hash 예제(요청 A, B, D, hit 찾기, 길이와 block 크기 바꾸기)(이 단계에서 더한 파일)
- fake_model.py   layer 2개짜리 가짜 모델(이 단계에서 layer를 하나 더했다)과, token 수만 셀 때 쓰는 NullModel

짝이 되는 실제 코드: vLLM, commit 47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b
https://github.com/vllm-project/vllm/tree/47ef7350bbd28f5b15d2d269cf3ad5e8c94ed00b/vllm/v1

실제 vLLM은 API server와 engine core가 다른 프로세스이고 GPU에서 진짜 모델을 돌린다.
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
