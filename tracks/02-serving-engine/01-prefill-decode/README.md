# 01. prefill과 decode: 첫 token은 왜 느리고 다음 token은 왜 빠를까

## 배우는 것
- 요청 하나가 prefill(prompt 전체를 한 번에 계산해 KV cache를 채움)과 decode(cache를 읽으며 token을 하나씩 냄)로 나뉘고, TTFT는 prefill의 시간, TPOT는 decode 한 step의 시간이라는 것.
- 두 단계 모두 weight 전체를 한 번 읽는다는 것. prefill은 그 읽기 한 번으로 token n개를 계산하고 decode는 1개를 계산한다. 그래서 FLOP/byte가 prefill은 prompt 길이만큼 커지고 decode는 1 근처에 머문다.
- roofline 하한 = max(FLOP / 초당 FLOP, byte / 대역폭). Qwen2.5-7B를 H100 SXM에 올리면 prefill은 344 token부터 compute-bound가 되고, decode는 4.58 ms 가운데 0.3%만 연산에 쓴다. token 하나당 비용은 decode가 337배 비싸다.
- 24GB GPU 한 장에서 vLLM으로 잰 Qwen3-0.6B의 TTFT와 TPOT가 하한과 얼마나 떨어져 있는지. 긴 prompt의 TTFT는 하한의 1.2~1.4배, TPOT는 약 1.8배였다.

## 준비
- 앞 lesson: 없음. 이 트랙의 첫 lesson이다. KV cache가 지나간 token의 Key와 Value를 저장해 둔다는 것을 안다고 본다.
- 실행 환경: [CPU]. 저장소 루트에서 `make setup`을 한 번 돌린다. 노트북의 Step 6은 저장된 GPU 기록(`logs/`)을 읽기만 한다. 기록을 새로 만들려면 [GPU 24GB]와 `../gpu/run_lesson.sh`가 필요하다.
- 파일
  - `roofline.py`: 모델 크기(`ModelShape`), GPU의 두 숫자(`Gpu`), prefill과 decode 한 번의 일(`prefill_cost`, `decode_cost`), 경계 찾기(`crossover_tokens`), 글의 CPU 측정표(`OPT125M_CPU_MEASURED`).
  - `run.py`: 모델·GPU·prompt 길이를 바꿔 가며 하한 표를 출력한다.
  - `test_roofline.py`: 글의 숫자를 지키는 테스트.
  - `walkthrough.ipynb`: 작은 예부터 GPU 기록까지 따라가는 노트북.
  - `logs/`: GPU 실행 기록. `env.txt`(실행 환경), `l01-latency.jsonl`(요청마다 한 줄), `l01.server-excerpt.log`(서버 시작 로그의 요점).

## 돌리기
이 폴더에서 돌린다.

```bash
cd tracks/02-serving-engine/01-prefill-decode
uv run python run.py                          # 글의 예: Qwen2.5-7B, H100 SXM, prompt 128/512/2048
uv run python run.py --model qwen3-0.6b --gpu ampere-24gb --prompt-lens 16 128 2048 7936 --context 2048
uv run pytest                                 # 글의 숫자를 지키는 테스트
uv run python -m solutions.check              # 과제 답 확인
uv run jupyter lab walkthrough.ipynb          # 작은 예, roofline 그림, GPU 기록
```

GPU 기록을 다시 만들 때(24GB GPU 한 장, vLLM 0.34.0 이미지와 Qwen3-0.6B를 미리 받아 둔다):

```bash
GPU=0 bash ../gpu/run_lesson.sh 01 ./out      # 서버를 띄우고 prompt 길이 7가지를 3번씩 재고 지운다
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `roofline.py` `ToyExample` | 같은 weight 96 byte를 읽고 token 4개와 1개를 계산하는 두 경우 |
| 2 | `roofline.py` `ModelShape.matmul_params`, `kv_bytes_per_token` | embedding과 lm_head를 빼는 까닭, token 하나의 KV = 2·L·KVH·hd·2 |
| 3 | `roofline.py` `prefill_cost` | 행렬곱 2·P_mm·n, lm_head는 마지막 위치 하나, attention L·H·2·n²·hd |
| 4 | `roofline.py` `decode_cost` | 계산은 token 하나인데 읽기는 weight 전체 + KV c개 |
| 5 | `roofline.py` `Cost.bound_ms`, `Gpu.ridge` | 하한 = 두 시간 중 큰 쪽, ridge = FLOPS / 대역폭 |
| 6 | `roofline.py` `crossover_tokens` | 연산 시간이 읽기 시간을 넘는 가장 작은 n을 이분 탐색으로 찾는 곳 |
| 7 | `run.py` `main` | 손잡이(`--model`, `--gpu`, `--prompt-lens`, `--context`) |
| 8 | `../gpu/client.py` | TTFT, TPOT, ITL을 stream의 token 도착 시각으로 재는 방법 |

## 바꿔 보기
1. `--gpu ampere-24gb --model qwen3-0.6b --prompt-lens 64 102 128`: 경계 102 token 앞뒤에서 시간을 정하는 쪽이 바뀌는 것을 본다.
2. `--context`를 512, 2048, 8192로 바꿔 decode의 읽기 시간이 문맥에 따라 얼마나 느는지 본다. Qwen2.5-7B는 8,192 token 요청 33개면 KV 읽기가 weight 읽기를 넘는다.
3. `roofline.py`에 `Gpu`를 하나 더 만든다(예: 대역폭만 두 배). 경계와 decode 하한이 각각 어떻게 움직일지 먼저 어림하고 돌려 본다.

## 예상 결과
`uv run python run.py`의 출력.

```
Qwen2.5-7B on H100 SXM: weight 15.23 GB, KV 57,344 B/token
ridge = 295 FLOP/byte, prefill이 compute-bound가 되는 길이 = 344 token
                  compute_ms  memory_ms  bound_ms  flop_per_byte  side
prefill n=128          1.693       4.55      4.55          109.9  memory
prefill n=512          6.808       4.55      6.81          441.4  compute
prefill n=2048        27.867       4.58     27.87         1796.4  compute
decode c=2048          0.015       4.58      4.58            1.0  memory
TTFT/TPOT 하한 비 = 6.1 (prompt 2048 token)
```

- prefill은 128 token에서는 읽기가, 512 token부터는 연산이 시간을 정한다. decode는 FLOP/byte 1.0으로 읽기가 정한다.
- 글의 CPU 측정표(OPT-125M)에서 TTFT/TPOT 비는 5.2, 4.9, 10.4, 15.2이고, prompt 1,024 token에서 decode는 token 하나당 prefill의 약 68배("70배 가까이")다.
- GPU 기록(24GB GPU 한 장, vLLM 0.34.0, Qwen3-0.6B, 요청 하나씩, 3번의 중앙값):

| prompt | TTFT(ms) | TPOT(ms) |
|---|---|---|
| 16 | 6.98 | 2.48 |
| 128 | 11.10 | 2.48 |
| 512 | 16.38 | 2.50 |
| 1,024 | 25.48 | 2.54 |
| 2,048 | 44.23 | 2.72 |
| 4,096 | 99.74 | 3.33 |
| 7,936 | 248.54 | 3.72 |

- `uv run pytest`는 이 폴더의 테스트 14개가 모두 통과한다.

GPU 기록은 측정 환경 하나의 값이다. 같은 급의 GPU라도 driver, vLLM 판, 함께 도는 다른 일에 따라 수 % 넘게 달라질 수 있다.

## 더 읽기
- 블로그 글: 「첫 token은 왜 느리고 다음 token은 왜 빠를까?」, 「GPU의 무엇이 token 속도를 정할까?」 ([blog.dorae222.com](https://blog.dorae222.com))
- Williams, Waterman, Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures", CACM 2009.
- NVIDIA H100 Tensor Core GPU Architecture 백서(H100 SXM5의 BF16 Tensor TFLOPS와 메모리 대역폭).
- vLLM 문서 Metrics 설계(`vllm:time_to_first_token_seconds`, `vllm:request_time_per_output_token_seconds`): https://github.com/vllm-project/vllm/blob/v0.34.0/docs/design/metrics.md
- vLLM 코드(v0.34.0)
  - 서버 쪽 TTFT·ITL 기록: https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/metrics/stats.py
  - Qwen3 모델 구현: https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/models/qwen3.py
- Qwen3-0.6B config: https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json
