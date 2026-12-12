# lesson 01 과제 답

## 과제 1
- ridge = FLOPS / 대역폭이므로 295에서 590 FLOP/byte로 두 배가 된다.
- prefill의 연산 시간은 n에 거의 비례하고 읽기 시간은 거의 그대로다. 그래서 경계도 거의 두 배인 684 token으로 간다(attention의 n² 항 때문에 정확히 두 배는 아니다).
- prompt 512 token의 하한은 6.81 ms에서 4.55 ms로 준다. 연산 시간이 3.40 ms로 반이 되어 읽기 시간 4.55 ms보다 짧아졌으므로 이제 읽기가 시간을 정한다. 연산을 두 배로 늘려도 TTFT는 반이 되지 않는다.

| GPU | ridge | 경계 | prompt 512 하한 | 시간을 정하는 쪽 |
|---|---|---|---|---|
| H100 SXM | 295 | 344 token | 6.81 ms | 연산 |
| FLOPS 두 배 | 590 | 684 token | 4.55 ms | 읽기 |

## 과제 2
- 문맥 0이면 batch 318에서 compute-bound가 된다. 한 step의 FLOP은 B·(2·P_mm + 2·V·D), 읽기는 2·P로 B와 상관없다.
- prefill의 경계(344)보다 작은 것은 lm_head 때문이다. prefill은 lm_head를 마지막 위치 하나에만 곱하지만, decode batch는 요청마다 다음 token을 골라야 하므로 요청 수만큼 곱한다. 요청 하나가 더하는 FLOP이 커서 더 작은 batch에서 경계에 닿는다.
- 문맥 2,048이면 요청 하나가 더하는 것은 FLOP 약 15.0 G와 KV 읽기 2,048 × 57,344 byte = 117 MB다. 그 비는 127 FLOP/byte로 ridge 295보다 작다. batch를 키울수록 한 step의 FLOP/byte는 이 127에 다가갈 뿐 295를 넘지 못한다.
- 그래서 긴 문맥의 decode는 batch로 weight 읽기를 나눠 써도 KV 읽기에 묶인다. KV를 줄이는 GQA, FP8 KV cache(lesson 06)가 decode 속도에 바로 이어지는 까닭이다.

## 과제 3
- prompt 16 token의 TPOT 중앙값은 2.48 ms다. decode 한 step이 읽는 byte(weight 1.19 GB와 문맥 약 80 token의 KV, 합 1.20 GB)를 그 시간으로 나누면 약 485 GB/s, 최대 대역폭의 52%다.
- 같은 prompt의 TTFT 중앙값 6.98 ms에서 prefill 하한 1.28 ms를 빼면 약 5.7 ms가 남는다. HTTP 요청과 응답 stream, tokenize, scheduler가 요청을 받아 첫 step을 짜는 시간, 원소별 연산과 kernel 실행 비용이 들어 있다.
- prompt가 2,048 token을 넘으면 TTFT가 하한의 1.2~1.4배로 붙는다. 고정 비용은 그대로인데 prefill 자체가 커져 비중이 작아지기 때문이다.
- 이 값은 이 실행 환경 하나의 값이다. GPU, driver, vLLM 판이 바뀌면 달라진다.
