"""mini_engine step03: KV cache block이 모자라면 running 맨 뒤 요청을 선점하고 나중에 다시 계산한다.

앞 단계(step02)의 scheduler에 KV cache block을 더했다. running 요청은 token을 받기 전에 block을 받아야 하고,
받지 못하면 running 목록 맨 뒤 요청을 선점한다. 선점된 요청은 block을 모두 돌려주고 waiting 맨 앞에서
기다렸다가, 다시 들어오면 prompt와 이미 낸 출력을 처음부터 다시 계산한다.

- api_server.py   문장 → token id → engine core → token id → 문장
- engine_core.py  step 하나 = schedule → execute_model → sample → update
- scheduler.py    token budget을 나누고, block이 모자라면 선점한다(이 단계에서 고친 곳)
- kv_cache_manager.py block을 나눠 주고 돌려받는다(이 단계에서 더한 파일)
- model_runner.py block 배열 하나에 Key·Value를 적고 모아 가짜 모델을 돌린다(이 단계에서 고친 곳)
- request.py      요청 하나의 상태(계산을 마친 token 수, 나온 token, 선점 횟수)
- config.py       모델 크기, 기본 token budget과 max_num_seqs, block 크기와 block 수
- processes.py    `vllm serve` 옵션에 따라 생기는 프로세스 수
- scenarios.py    글의 선점 예제(block 10개에 요청 넷)와 실제 규모의 재계산 예제를 돌리는 함수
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
