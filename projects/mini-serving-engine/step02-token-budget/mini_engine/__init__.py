"""mini_engine step02: 여러 요청에게 token budget을 나누는 순서와 손잡이.

앞 단계(step01)의 engine loop에, scheduler가 running 요청을 먼저 받고 waiting 요청을 들어온 순서대로 받는
규칙과 손잡이 셋(enable_chunked_prefill, long_prefill_token_threshold, max_num_seqs)을 더했다.

- api_server.py   문장 → token id → engine core → token id → 문장
- engine_core.py  step 하나 = schedule → execute_model → sample → update
- scheduler.py    running 먼저, waiting은 FCFS로 token budget을 나눈다(이 단계에서 고친 곳)
- model_runner.py 계산할 위치를 모아 가짜 모델을 돌리고 마지막 위치의 logits만 만든다
- request.py      요청 하나의 상태(계산을 마친 token 수, 나온 token)
- config.py       모델 크기, 기본 token budget과 max_num_seqs, scheduler 손잡이
- processes.py    `vllm serve` 옵션에 따라 생기는 프로세스 수
- scenarios.py    글의 예제(요청 A, B, C, D)와 실제 규모 예제를 돌리는 함수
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
