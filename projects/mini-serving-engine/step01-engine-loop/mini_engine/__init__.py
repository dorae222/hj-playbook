"""mini_engine step01: 요청 하나가 step 루프를 지나 token 하나씩 나오기까지.

이 단계의 패키지는 vLLM V1 engine의 뼈대만 옮긴다.

- api_server.py   문장 → token id → engine core → token id → 문장
- engine_core.py  step 하나 = schedule → execute_model → sample → update
- scheduler.py    token budget 안에서 요청마다 이번 step에 계산할 token 수를 정한다
- model_runner.py 계산할 위치를 모아 가짜 모델을 돌리고 마지막 위치의 logits만 만든다
- request.py      요청 하나의 상태(계산을 마친 token 수, 나온 token)
- config.py       모델 크기와 기본 token budget 같은 상수와 그 출처
- processes.py    `vllm serve` 옵션에 따라 생기는 프로세스 수
- scenarios.py    글의 예제를 돌려 step마다 무엇이 일어났는지 모으는 함수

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
