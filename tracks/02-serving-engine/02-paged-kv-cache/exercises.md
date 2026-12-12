# lesson 02 과제

답은 `solutions/answers.md`에, 답을 확인하는 코드는 `solutions/check.py`에 있다(`uv run python -m solutions.check`).

## 과제 1. block이 모자라면
글의 요청 넷을 block 12개가 아니라 8개(0번 null block 포함)로 돌린다고 하자.
- 몇 번째 step에서 block이 모자랄까? 노트북 Step 1의 표에서 step마다 쓰인 block 수를 세어 먼저 어림한다.
- 글의 순서를 끝까지 돌리는 가장 작은 block 수는 몇 개일까?
- block_size를 2로 줄이면 가장 작은 block 수와 찬 비율은 어떻게 될까? block 수와 칸 수(block 수 × block_size)를 나눠 생각한다.

`KVCacheManager`를 직접 만들어 `SCHEDULE`을 따라가며 `allocate`가 `ValueError`를 내는 step을 찾는다.

## 과제 2. KV cache를 100,000 token 잡으려면
CPU 글의 예(Qwen2.5-0.5B, 메모리 한도 4 GiB, warmup 뒤 엔진이 쓰는 메모리 2.78 GiB)에서 KV cache를 100,000 token 잡고 싶다.
- KV cache에 몇 GiB가 필요할까?
- `gpu_memory_utilization`을 얼마 이상으로 두어야 할까? 엔진이 쓰는 몫은 util에 상관없이 거의 같다고 본다(노트북 Step 5의 `engine_gib`).
- 글에서 0.425로 띄우면 vLLM이 시작하지 않았다. 같은 셈으로 그 까닭을 설명한다.

## 과제 3. FP8 KV cache는 왜 2배가 아닐까
lesson 06의 GPU 기록에서 `--kv-cache-dtype fp8`로 띄운 서버는 `Extended KV cache to 1504 blocks (5.14 GiB)`를 찍었다. 같은 예산(util 0.35)의 BF16 서버는 856 block(5.85 GiB)이었다.
- FP8이면 token 하나의 KV는 몇 byte일까? block 1,504개는 token 몇 개일까?
- token 수는 BF16의 몇 배일까? 2배에서 모자란 만큼을 KV cache에 쓴 GiB로 설명한다.
- 노트북 Step 6처럼 lesson 06의 기동 로그에서 `Memory after warmup`과 `CUDAGraph memory`를 찾아, 무엇이 메모리를 더 썼는지 본다.
