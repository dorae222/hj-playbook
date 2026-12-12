# lesson 03 과제 답

## 과제 1
- continuous batching은 여전히 6 step이고, 기다린 step의 합은 2에서 **1**로 준다. D는 도착한 step 3에 바로 들어간다(자리가 넷이라 A, B, C가 돌아도 한 자리가 남는다).
- 남은 1 step은 **B**의 것이다. step 1에 A의 prompt 6 token과 B의 2 token으로 budget 8이 다 차서 B의 prompt 마지막 1 token이 step 2로 밀렸다. 자리가 아니라 budget이 막은 것이라 budget을 16으로 늘리면 기다림이 **0**이 된다(노트북 Step 4의 표, seqs 4 · budget 16).
- static batching은 **10 step, 기다림 11**로 그대로다. step 1에 도착해 있던 요청이 A, B 둘뿐이라 자리가 넷이어도 batch는 A, B로 같고, C와 D는 A가 끝나는 step 6까지 기다린다. static에서 기다림을 줄이는 것은 자리 수가 아니라 batch를 다시 짜는 시점이다.

## 과제 2
- E는 step 2에 왔지만 자리 셋(A, B, C)이 차 있어 기다리다가, B가 끝난 다음 step 4에 들어간다. prompt는 **6, 6, 7, 1** token으로 네 step에 나뉘어 들어간다. 앞의 세 조각은 A와 C의 decode가 쓰고 남은 budget이고, 마지막 1 token은 A가 끝난 뒤 step 7에 들어간다. E의 첫 token은 **step 7**이다.
- D의 첫 token은 step 4에서 **step 7**로 3 step 늦어진다. step 4~6의 waiting 열에 D가 남아 있다. step 4와 5는 자리 셋이 A, C, E로 차 있다. E가 도착 순서로 D보다 앞이라 B가 비운 자리를 먼저 잡았다. step 6은 C가 끝나 자리가 하나 비지만, A 1 + E 7 = 8로 budget이 남지 않는다. 전체는 9 step이다.
- 긴 prompt 하나가 step마다 budget을 거의 다 쓰면, 같은 step의 decode 요청은 token을 하나씩만 받는다. 그 step 하나가 길어지면 decode 요청의 token 간격도 길어진다. budget을 얼마로 두면 decode가 덜 끊기는지가 lesson 04의 질문이다.

## 과제 3
- delay 0: **A / BC / D**. A는 0 ms에 혼자 실행된다(4 + 1 = 5 ms까지). 그동안 B, C가 와서 5 ms에 둘이 묶이고, batch가 차서 D는 다음 batch로 간다.
- delay 1 ms: **AB / CD**. A가 1 ms를 기다리는 동안 B가 와서 batch 2가 차므로 곧바로 실행한다. C, D도 같은 식으로 묶인다.
- 실행 횟수는 3번에서 2번으로 준다. batch 크기가 2이면 다음 요청 하나만 오면 되므로, 요청 간격(1 ms)만큼 기다리는 것으로 batch를 채울 수 있다. delay를 요청 간격보다 짧게 두면 이런 이득이 없다.
- 노트북의 표에서 각 batch의 시작·끝 시각을 보려면 `dynamic_batching(arrivals, 2, 1.0, linear_exec_ms())`의 `Batch`를 출력한다.

## 과제 4
- 기록의 TPOT 중앙값은 `max_num_seqs` 1에서 2.48 ms, 8에서 3.19 ms다.
- 1: 자리 하나를 2.48 × 127 = 0.315초 차지하므로 1 / 0.315 = **3.2 req/s**다. 기록은 **3.07 req/s**다.
- 8: 3.19 × 127 = 0.405초, 8 / 0.405 = **19.7 req/s**다. 기록은 **18.04 req/s**다. 어림이 조금 큰 것은 새 요청의 prefill이 decode step에 끼어 그 step이 길어지는 몫을 뺐기 때문이다.
- 64: 요청 64개가 한꺼번에 들어가 기다리는 요청이 없다. 자리가 한 번만 채워지므로 "자리 수 / 차지 시간"은 맞지 않고, 처리량은 한 batch의 시간(prefill 약 0.2초 + 127 step × 7.21 ms ≈ 1.1초)으로 정해진다. 기록은 64 / 1.14초 = **56.11 req/s**다.

| max_num_seqs | TPOT 중앙값 | 어림 req/s | 기록 req/s |
|---|---|---|---|
| 1 | 2.48 ms | 3.2 | 3.07 |
| 8 | 3.19 ms | 19.7 | 18.04 |
| 64 | 7.21 ms | (맞지 않음) | 56.11 |
