# 06. 양자화: FP8 weight, group INT4, FP8 KV cache는 무엇을 얼마나 줄일까

## 배우는 것
- FP8 E4M3는 부호 1, 지수 4, 가수 3 bit다. per-tensor scale = max|x| / 448로 값을 448 안에 옮기면 값의 크기와 상관없이 최대 상대 오차가 0.0491로 같다. scale을 1.0에 두면 큰 값은 448에서 잘리고 작은 값은 0이 된다.
- AWQ·GPTQ의 group INT4는 input g개마다 scale과 zero를 하나씩 둔다. 글의 8 × 8 예에서 AWQ의 첫 word는 0x0a050902이고, vLLM은 이를 한 열의 input 8개를 차례로 담은 standard 배치(0x50d1f0c2)로 다시 묶는다.
- 4096 × 4096 Linear는 BF16 33,554,432 B, AWQ g128 8,716,288 B(4.15625 bit/weight), FP8 16,777,220 B다. KV cache는 dtype의 byte 수만큼 줄어, 같은 4 GiB에 bf16 32,768 token, fp8 65,536 token이 든다.
- 24GB GPU 한 장의 Qwen3-0.6B(util 0.35)에서 `--quantization fp8`은 weight를 1.12 GiB에서 0.74 GiB로 줄여 KV를 856 block에서 920 block으로 늘린다. `--kv-cache-dtype fp8`은 KV token을 54,784에서 96,256으로 늘리는데, 2배가 아니라 1.76배다.

## 준비
- 앞 lesson: 02(KV cache 크기와 block), 01(decode가 무엇을 읽는가).
- 실행 환경: [CPU]. 저장소 루트에서 `make setup`을 한 번 돌린다. 노트북의 Step 5는 저장된 GPU 기록(`logs/`)을 읽기만 한다. 기록을 새로 만들려면 [GPU 24GB]와 `../gpu/run_lesson.sh`가 필요하다.
- 파일
  - `quant.py`: E4M3 반올림(`to_e4m3`, `fp8_quant`), group INT4와 AWQ 묶기(`group_quant`, `pack_awq`, `awq_to_standard`, `unpack_standard`, `slots`), 크기 계산(`linear_sizes`, `int4_bits_per_weight`, `kv_block_bytes`, `kv_bytes_per_token`, `kv_tokens_that_fit`, `kv_room_upper_bound`), GPU 기록 읽기(`ServerMemory`, `parse_server_log`, `kv_gib_from_blocks`, `qwen3_06b_params`, `qwen3_06b_weight_gib`).
  - `run.py`: FP8 첫 행과 scale 표, INT4 묶기, Linear 크기 표, 7B 모델의 KV 용량 표를 출력한다.
  - `test_quant.py`: 두 글의 표와 GPU 기록의 숫자를 지키는 테스트.
  - `walkthrough.ipynb`: E4M3 눈금부터 GPU 기록까지 따라가는 노트북.
  - `exercises.md`, `solutions/`: 과제와 답, 답을 확인하는 코드.
  - `logs/`: GPU 실행 기록. `env.txt`(실행 환경), `l06-{bf16,fp8,kvfp8}.jsonl`(요청별 TTFT·TPOT·e2e와 부하 합계), `l06-*.server-excerpt.log`(서버 시작 로그의 요점).

## 돌리기
이 폴더에서 돌린다.

```bash
cd tracks/02-serving-engine/06-quantization
uv run python run.py                                  # 글의 값: 8x8 예제 g4, Linear g128, util 0.92
uv run python run.py --group 2 --linear-group 32      # group을 줄이면 오차와 크기가 어떻게 오가나
uv run python run.py --util 0.9                       # KV에 남는 메모리와 32K 요청 수
uv run pytest                                         # 글과 기록의 숫자를 지키는 테스트
uv run python -m solutions.check                      # 과제 답 확인
uv run jupyter lab walkthrough.ipynb
```

GPU 기록을 다시 만들 때(24GB GPU 한 장, vLLM 0.34.0 이미지와 Qwen3-0.6B를 미리 받아 둔다):

```bash
GPU=0 bash ../gpu/run_lesson.sh 06 ./out   # bf16, --quantization fp8, --kv-cache-dtype fp8 서버를 차례로 띄운다
```

서버마다 같은 질문을 3번(64 token) 보내고, 이어서 요청 64개(prompt 512, 출력 128)를 동시 32로 보낸다.

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `quant.py` 머리 docstring | OFP8 규격과 vLLM의 어느 곳에 대응하는지, 줄인 것 |
| 2 | `quant.py` `to_e4m3`, `fp8_quant` | 지수 구간마다 8칸인 눈금, scale이 값을 448 안에 옮기는 일 |
| 3 | `quant.py` `group_quant`, `GroupQuant.dequant` | group마다 scale과 zero, 오차 상한 scale / 2 |
| 4 | `quant.py` `pack_awq`, `awq_to_standard`, `slots` | int32 하나에 4-bit 8개를 담는 두 순서 |
| 5 | `quant.py` `linear_sizes`, `kv_block_bytes`, `kv_bytes_per_token` | weight와 KV의 byte 수 |
| 6 | `quant.py` `parse_server_log`, `qwen3_06b_weight_gib` | 서버 로그의 메모리 줄과 손 계산을 맞추는 법 |
| 7 | `../gpu/run_lesson.sh` `lesson_06` | GPU 기록을 만든 세 서버와 요청 |

## 바꿔 보기
1. `--group 2`로 8 × 8 예제를 돌리면 복원 오차가 0.0580에서 0.0473으로 준다. group이 작으면 scale이 작아지기 때문이다. 대신 `--linear-group 32`의 bit/weight는 4.625로 g128(4.15625)보다 크다.
2. `fp8_quant(W_FP8 * 0.01, 1.0)`처럼 scale을 1.0에 두고 값을 줄이면 16개 중 4개가 0이 된다. FP8 KV cache를 보정 없이 켜면 scale이 1.0이라는 점과 견준다.
3. `--util 0.9`로 KV에 남는 메모리의 상한이 어떻게 바뀌는지 본다. 실제 서버는 activation과 CUDA graph 몫을 더 뺀다는 점을 GPU 기록의 "Graph capturing" 줄로 확인한다.

## 예상 결과
`uv run python run.py`의 출력(FP8 부분과 INT4 부분).

```
[FP8] scale = 0.0015848, W[0]/scale = [ 265.01 -195.61  410.14   50.48]
      e4m3 = [ 256. -192.  416.   52.], dequant = [ 0.40571 -0.30429  0.65929  0.08241]
   input   scale  clipped  subnormal  zero  max_rel_err
W x 1000 max/448        0          0     0       0.0491
W x 1000     1.0        4          0     0       0.3690
   W x 1 max/448        0          0     0       0.0491
   W x 1     1.0        0          0     0       0.0566
W x 0.01 max/448        0          0     0       0.0491
W x 0.01     1.0        0         16     4       1.0000

[INT4 g4] q[0,:] = [2, 5, 0, 0, 9, 10, 0, 0], q[:,0] = [2, 12, 0, 15, 1, 13, 0, 5]
  zeros[:,0] = [10, 15], scales[:,0] = [0.0707 0.0227]
  AWQ qweight[0,0] = 0x0a050902 slots [2, 0, 9, 0, 5, 0, 10, 0] shape (8, 1)
  standard[0,0]    = 0x50d1f0c2 slots [2, 12, 0, 15, 1, 13, 0, 5] shape (1, 8)
  max|W - dequant| = 0.0580
```

- 마지막 표는 글 B의 7B 모델이다. KV에 남는 메모리의 상한은 24 GB × 0.92 − 15.23 GB = 6.85 GB이고, 32K 요청이 bf16이면 3.64개, fp8이면 7.29개 든다.
- GPU 기록(24GB GPU 한 장, vLLM 0.34.0, Qwen3-0.6B, util 0.35, 요청 64개를 동시 32로, prompt 512, 출력 128, 값은 중앙값):

| 서버 | weight | KV cache | KV token | CUDA graph | attention | TPOT | 출력 token/s |
|---|---|---|---|---|---|---|---|
| bf16 | 1.12 GiB | 856 block(5.85 GiB) | 54,784 | 0.42 GiB | FLASH_ATTN | 7.45 ms | 3,778 |
| `--quantization fp8` | 0.74 GiB | 920 block(6.29 GiB) | 58,880 | 0.42 GiB | FLASH_ATTN | 6.70 ms | 4,115 |
| `--kv-cache-dtype fp8` | 1.12 GiB | 1,504 block(5.14 GiB) | 96,256 | 0.73 GiB | FLASHINFER | 6.08 ms | 4,519 |

- `--quantization fp8`은 이 GPU에 FP8 연산이 없어 Marlin kernel로 weight만 FP8로 담는다(로그의 "Weight-only FP8 compression"). embedding은 bf16으로 남아 weight는 절반이 아니라 0.66배다.
- `--kv-cache-dtype fp8`은 attention을 FlashInfer로 바꾼다. CUDA graph가 0.31 GiB 커지고 warmup 뒤 남은 메모리가 0.73 GiB 줄어 KV 메모리가 5.85 GiB에서 5.14 GiB로 작아졌다. 그래서 token은 2배가 아니라 1.76배다. 처음 어림("Available KV cache memory")은 두 서버 모두 6.37 GiB로 최종 값과 다르다.
- 같은 질문의 답은 세 서버 모두 "The sky appears blue during the day because of Rayleigh scattering"으로 시작하고 뒤로 가며 조금씩 달라진다.
- `uv run pytest`는 이 폴더의 테스트 33개가 모두 통과한다.

GPU 기록은 측정 환경 하나에서 한 번씩 잰 값이다. 0.6B 모델은 weight가 작아 KV를 읽는 몫이 크다. 큰 모델에서는 weight를 줄이는 쪽의 효과가 더 클 수 있다. Hopper처럼 FP8 연산이 있는 GPU에서는 `--quantization fp8`이 W8A8로 돌아 결과가 달라진다.

## 더 읽기
- 블로그 글: 「--quantization awq_marlin을 주면 Marlin kernel로 갈까?」(vLLM 양자화 읽기 시리즈), 「Ampere GPU에서 FP8 KV cache를 켜면 무엇이 달라질까?」 ([blog.dorae222.com](https://blog.dorae222.com))
- OCP 8-bit Floating Point Specification(OFP8) rev 1.0: https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-12-01-pdf-1
- Lin 외, "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration", MLSys 2024. https://arxiv.org/abs/2306.00978
- Frantar 외, "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers", ICLR 2023. https://arxiv.org/abs/2210.17323
- vLLM 문서, Quantized KV Cache: https://github.com/vllm-project/vllm/blob/v0.34.0/docs/features/quantization/quantized_kvcache.md
- vLLM AWQ를 standard 배치로 다시 묶는 코드(v0.34.0): https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/quantization/auto_awq.py
- vLLM 메모리 줄을 찍는 코드(v0.34.0): https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu_worker.py
