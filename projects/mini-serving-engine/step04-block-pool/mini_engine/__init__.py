"""mini_engine step04: block pool이 빈 block 줄과 hash 표로 KV cache block을 나눠 주고 돌려받는다.

앞 단계(step03)의 KVCacheManager는 빈 block id 목록 하나였다. 이 단계에서 그 아래에 block pool을 둔다.
빈 block은 양방향 연결 목록 한 줄에 서고, 앞에서 꺼내 준다. 끝난 요청의 block은 끝 block부터 줄 뒤에
붙이고(hash가 없는 block은 줄 앞에), 꽉 찬 block은 hash 표에 남겨 둔다. 다음 요청의 앞 token이 같으면
그 block을 다시 쓰고(prefix cache hit), 그만큼 계산하지 않는다. 줄에서 꺼낸 block에 hash가 있으면
그때 hash 표에서 지운다(eviction). 0번 block은 null block이라 요청에게 주지 않는다.

- api_server.py   문장 → token id → engine core → token id → 문장
- engine_core.py  step 하나 = schedule → execute_model → sample → update
- scheduler.py    token budget을 나누고, block이 모자라면 선점한다. waiting 요청의 hit을 센다(이 단계에서 고친 곳)
- kv_cache_manager.py hit을 찾고, block pool에서 block을 꺼내 주고, 끝 block부터 돌려준다(이 단계에서 다시 쓴 파일)
- block_pool.py   빈 block 줄, hash 표, null block, touch와 eviction(이 단계에서 더한 파일)
- kv_cache_utils.py 꽉 찬 block의 hash(이 단계에서 더한 파일)
- model_runner.py block 배열 하나에 Key·Value를 적고 모아 가짜 모델을 돌린다
- request.py      요청 하나의 상태(계산을 마친 token 수, 나온 token, 선점 횟수)
- config.py       모델 크기, 기본 token budget과 max_num_seqs, block 크기와 block 수, prefix caching
- processes.py    `vllm serve` 옵션에 따라 생기는 프로세스 수
- scenarios.py    글의 block pool 예제(block 8개에 요청 A, C, B)와 앞 단계의 선점 예제를 돌리는 함수
- fake_model.py   가짜 모델과, token 수만 셀 때 쓰는 NullModel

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
