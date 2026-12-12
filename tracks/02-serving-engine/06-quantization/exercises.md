# lesson 06 과제

답은 `solutions/answers.md`에 있고, 답을 확인하는 코드는 `solutions/check.py`에 있다(`uv run python -m solutions.check`).

## 과제 1. 행마다 scale을 두면
글의 4 × 4 weight `W_FP8`은 tensor 전체에 scale 하나(max|W| / 448)를 쓴다. 행마다 그 행의 max로 scale을 따로 잡으면 어떻게 될까?
- 최대 절대 오차와 행별 최대 상대 오차를 per-tensor와 견준다.
- 어느 행은 오차가 그대로일까? 그 까닭을 scale로 설명한다.

`Q.fp8_quant(Q.W_FP8[i : i + 1])`로 행 하나씩 바꿔 본다.

## 과제 2. group 크기와 오차
글의 8 × 8 weight `W_INT4`를 group 2, 4, 8로 양자화한다.
- 복원 오차의 최댓값은 어떻게 바뀔까? group이 커지면 왜 오차가 커지는지 scale로 설명한다.
- 4096 × 4096 Linear에서 g32, g64, g128의 bit/weight를 구하고, 오차와 크기가 서로 오가는 관계를 한 줄로 적는다.

`uv run python run.py --group 2`, `--linear-group 32`로 표를 본다.

## 과제 3. `--quantization fp8`의 weight는 왜 절반이 아닐까
GPU 기록(`logs/l06-bf16.server-excerpt.log`, `logs/l06-fp8.server-excerpt.log`)의 "Model loading took" 줄은 1.12 GiB와 0.74 GiB다.
- `Q.qwen3_06b_params()`로 Qwen3-0.6B의 parameter를 Linear, embedding, norm으로 나눈다. Linear의 몫은 얼마일까?
- Linear만 1 byte로 두고 나머지를 bf16으로 두면 weight는 몇 GiB일까? 로그와 견준다.
- weight가 줄어든 만큼 KV cache는 몇 block 늘었을까?

## 과제 4. FP8 KV는 왜 2배가 아닐까
글 B는 FP8 KV면 token 하나의 KV가 절반이라 담는 token이 2배라고 계산한다. GPU 기록의 `--kv-cache-dtype fp8` 서버는 1.76배를 담았다.
- bf16 서버와 같은 KV 메모리(856 block × bf16 block 크기)를 FP8로 쓴다면 몇 token일까?
- 두 서버 로그에서 "Graph capturing", "Memory after warmup", "Extended KV cache" 줄을 견주어 FP8 KV 서버의 KV 메모리가 줄어든 까닭을 적는다. attention backend는 무엇으로 바뀌었을까?
- 동시 32 부하(`logs/l06-*.jsonl`의 `mode == "load"`)의 TPOT 중앙값을 세 서버에서 구해 bf16과 견준다.
