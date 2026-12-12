# lesson 06 과제 답

## 과제 1
- per-tensor scale은 0.71 / 448 = 0.0015848이다. 행마다 그 행의 max(0.65, 0.53, 0.71, 0.58)로 잡으면 scale은 0.001451, 0.001183, 0.001585, 0.001295가 된다.
- 최대 절대 오차는 **0.02286에서 0.01643**으로 줄었다. 행별 최대 상대 오차는 **0.0265, 0.0411, 0.0491, 0.0357**이다.
- 셋째 행은 tensor 전체의 max 0.71을 담고 있어 scale이 per-tensor와 같다. 그래서 오차도 그대로 **0.0491**이고, tensor 전체의 최대 상대 오차도 0.0491로 남는다.
- FP8은 부동소수점이라 값이 지수 구간 안에서 8칸 눈금에 놓인다. subnormal이나 448 넘김이 없으면 상대 오차는 scale과 상관없이 반 칸(1/16) 아래다. 행마다 scale을 두어도 값이 눈금의 어디에 놓이는지만 바뀐다. 행끼리 크기가 수십 배 넘게 차이 나서 작은 행이 subnormal로 떨어질 때 행별 scale이 크게 효과를 낸다(글 A의 scale 표에서 W × 0.01에 scale 1.0을 쓴 줄).

## 과제 2
- 복원 오차의 최댓값은 g2 **0.0473**, g4 **0.0580**, g8 **0.0653**이다.
- scale은 group 안의 (max − min) / 15다. group이 크면 범위가 넓은 값들이 한 group에 들어가 scale이 커지고, 반올림 오차의 상한(scale / 2)도 커진다.
- 4096 × 4096 Linear에서 bit/weight는 g32 **4.625**, g64 **4.3125**, g128 **4.15625**다. group을 줄이면 오차는 줄지만 scale과 zero가 늘어 크기가 커진다.

## 과제 3
- parameter는 Linear **440,401,920**, embedding **155,582,464**(lm_head와 함께 쓴다), norm **65,536**, 모두 **596,049,920**개다. Linear의 몫은 **73.9%**다.
- Linear만 1 byte로 두면 weight는 **1.11 GiB에서 0.70 GiB**로 줄어든다. 로그는 **1.12 GiB에서 0.74 GiB**다. 0.66배로, 절반까지 줄지 않는다. embedding과 norm은 bf16으로 남기 때문이다. 어림보다 0.04 GiB 많은 몫은 이 기록만으로는 가를 수 없다.
- weight와 그 밖의 메모리("Actual usage … consumed memory")가 1.36 GiB에서 0.95 GiB로 0.41 GiB 줄었고, KV cache는 **856 block에서 920 block**으로 **64 block**(4,096 token, 5.85 → 6.29 GiB) 늘었다.

## 과제 4
- bf16 서버의 KV 메모리(856 block)를 FP8로 쓰면 block 크기가 절반이라 1,712 block, **109,568 token**이다. bf16의 2배다. 실제로는 **1,504 block, 96,256 token**으로 **1.76배**다.
- KV에 쓴 메모리가 **5.85 GiB에서 5.14 GiB**로 0.71 GiB 줄었다. attention backend가 **FLASH_ATTN에서 FLASHINFER**로 바뀌었다(글 B: Ampere의 FlashAttention 2는 KV로 fp16·bf16만 받는다). CUDA graph가 **0.42 GiB에서 0.73 GiB**로 0.31 GiB 커졌고, warmup 뒤 남은 메모리가 **21.33 GiB에서 20.6 GiB**로 0.73 GiB 줄었다. vLLM v0.34.0은 warmup 뒤 남은 메모리로 KV의 최종 크기를 정하므로, 이 차이만큼 KV가 작아졌다.
- 처음 어림인 "Available KV cache memory"는 두 서버 모두 6.37 GiB다. warmup 전의 값이라 최종 KV와 다르다. FP8 KV의 이득을 셀 때는 "Extended KV cache to N blocks" 줄을 본다.
- 동시 32 부하의 TPOT 중앙값은 bf16 **7.45 ms**, fp8 weight **6.70 ms**(0.90배), FP8 KV **6.08 ms**(0.82배)다. 출력 처리량은 3,778, 4,115, 4,519 token/s다.
- 요청 하나씩 보낸 질문(64 token)의 TPOT 중앙값은 2.49, 2.24, 2.43 ms로 fp8 weight 0.90배, FP8 KV 0.98배다. 요청 하나는 KV가 작아 weight를 읽는 시간이 크고, 부하에서는 KV가 커진다. 요청 32개가 평균 576 token씩 들고 있으면 bf16 KV는 어림 1.97 GiB로 weight(1.11 GiB)보다 크다. 그래서 부하에서는 KV를 절반으로 줄인 쪽이 더 빨라졌다고 읽을 수 있다. 이 기록은 한 번씩 잰 값이라 몇 %의 차이는 잡음일 수 있다.

| 설정 | weight | KV block | KV token | CUDA graph | TPOT(부하) | TPOT(하나) |
|---|---|---|---|---|---|---|
| bf16 | 1.12 GiB | 856 | 54,784 | 0.42 GiB | 7.45 ms | 2.49 ms |
| `--quantization fp8` | 0.74 GiB | 920 | 58,880 | 0.42 GiB | 6.70 ms | 2.24 ms |
| `--kv-cache-dtype fp8` | 1.12 GiB | 1,504 | 96,256 | 0.73 GiB | 6.08 ms | 2.43 ms |
