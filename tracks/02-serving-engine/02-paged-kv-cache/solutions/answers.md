# lesson 02 과제 답

## 과제 1
- step마다 쓰인 block 수는 3, 5, 5, 6, 8, 5다(노트북 Step 1). block 8개면 null block을 빼고 7개라 **step 5**에서 8개째를 줄 수 없다. 이 step에 C와 D가 동시에 새 block을 하나씩 받는다.
- 끝까지 돌리는 가장 작은 block 수는 **9개**(null 포함)다. 가장 많이 쓰는 step 5의 8개 + null block 1개.
- block_size 2면 step 5에 A 10 token(5개), C 9 token(5개), D 5 token(3개)으로 13개가 필요해 가장 작은 block 수는 **14개**다. block 수는 늘지만 칸 수는 26칸으로 block_size 4의 32칸보다 적다. 찬 비율은 **93.8%**(105 / 112)다.
- 실제 vLLM은 block이 모자라기 전에 스케줄러가 새 요청을 넣지 않거나, 돌던 요청의 block을 빼앗고 나중에 다시 계산한다(preemption, lesson 07).

## 과제 2
- 100,000 token × 12,288 byte = 1,228,800,000 byte = **1.14 GiB**.
- 예산 = 엔진 2.78 GiB + KV 1.14 GiB = 3.92 GiB. 4 GiB로 나누면 util **0.981 이상**이다. 0.98로는 모자라고, 이렇게 높이면 다른 프로세스가 쓸 여유가 거의 없다.
- 0.425면 예산이 1.70 GiB인데 엔진이 이미 2.75 GiB 넘게 쓴다. 남는 메모리가 음수라 KV cache block을 하나도 만들 수 없고, vLLM은 시작하지 않는다.

## 과제 3
- FP8은 1 byte라 token 하나가 2 × 28 × 8 × 128 × 1 = **57,344 byte**로 BF16의 절반이다. block 하나(64 token)는 3.5 MiB다.
- 1,504 × 64 = **96,256 token**, GiB로는 5.14 GiB다. BF16의 54,784 token보다 **1.76배** 많다.
- 2배가 아닌 것은 KV cache에 쓴 메모리가 5.85 GiB에서 5.14 GiB로 0.71 GiB 줄었기 때문이다(1.76 = 2 × 5.14 / 5.85).

| 기록 | CUDA graph | warmup 뒤 남은 메모리 | KV cache |
|---|---|---|---|
| BF16(lesson 02, util 0.35) | 0.42 GiB | 21.33 GiB | 5.85 GiB, 856 block |
| FP8 KV(lesson 06, util 0.35) | 0.73 GiB | 20.60 GiB | 5.14 GiB, 1,504 block |

- FP8 KV cache를 켠 서버는 attention backend가 FLASHINFER로 바뀌었고, CUDA graph만 0.31 GiB를 더 썼다. 나머지 엔진 몫까지 더해 warmup 뒤 남은 메모리가 0.73 GiB 적었고, KV cache도 그만큼(0.71 GiB) 작아졌다. 예산은 같아도 엔진이 쓰는 몫이 설정에 따라 달라지므로, KV cache 크기는 늘 기동 로그의 block 수로 확인한다.
