# lesson 07 과제 답

## 과제 1
- preemption은 **block 8개**부터 사라진다. A(3 block), C(3 block), D(2 block)가 함께 도는 step에서 8 block을 쥔다.
- block 5개에서는 B가 step 3에 끝나 step 4에 자리가 나도 A(3 block)와 C(2 block)가 5 block을 다 쥐고 있어 D가 들어가지 못한다. step 5에 C가 block 하나를 더 원할 때 running의 맨 뒤가 C라서 **C가 밀려난다**. C는 TPOT 33.3 ms로 조건을 어기고, D는 step 7에야 들어가 TTFT 100 ms로 조건을 어긴다.
- block 3개와 4개에서는 C와 D가 A가 끝난 step 7에야 들어간다. 둘 다 **TTFT 120 ms**로 조건을 어긴다. preemption은 그 뒤에 D에서 한 번 일어난다. preemption 수는 block 6개와 같은 1인데 나빠진 것은 주로 대기(TTFT)다.

| block | preemption | goodput(req/s) | 조건을 지킨 요청 |
|---|---|---|---|
| 3 | step 9, D | 8.33 | A, B |
| 4 | step 10, D | 9.09 | A, B |
| 5 | step 5, C | 11.11 | A, B |
| 6~7 | step 5, D | 21.43 | A, B, C |
| 8 이상 | 없음 | 33.33 | A, B, C, D |

## 과제 2
- client의 실제 E2EL은 p50 **294.06 ms**, p99 **312.79 ms**다. 기본 경계로 보간하면 p50 **200.0 ms**, p99 **492.0 ms**다. 32개 가운데 24개가 첫 bucket (0, 0.3]에 들어, p50은 그 안의 2/3 지점인 0.2초가 된다. 나머지 8개는 (0.3, 0.5]에 들어 p99는 그 bucket의 96% 지점이 된다.
- 경계를 25 ms 간격으로 바꾸면 p50 **291.67 ms**, p99 **324.0 ms**로 실제에 가까워진다. 분위의 오차는 bucket 폭을 넘지 않는다.
- queue 시간의 평균은 **0.75 ms**인데 p50 보간값은 **150.0 ms**다. 첫 경계가 0.3초라 32개가 모두 (0, 0.3]에 들고, 보간은 그 안에 표본이 고르게 퍼져 있다고 보기 때문이다. 평균(`_sum` / `_count`)은 경계와 상관없이 정확하다. 분위를 읽을 때는 그 값이 어느 bucket 안에서 보간되었는지 함께 본다.

## 과제 3
- 구간 평균은 queue **0.75 ms**, prefill **45.95 ms**, decode **240.42 ms**, inference **286.37 ms**다. prefill + decode = inference가 맞는다.
- TTFT 평균 54.12 ms에서 queue와 prefill을 빼면 **7.42 ms**, E2EL 평균 294.38 ms에서 queue와 inference를 빼면 **7.26 ms**가 남는다. 요청이 server에 들어와 엔진의 대기열에 오르기 전까지와 결과가 엔진을 나와 응답이 되기까지(토큰화, 프로세스 사이 전달)의 시간이다. 이 기록만으로는 둘을 가를 수 없다.
- client 평균은 server 평균보다 TTFT가 **2.82 ms**, E2EL이 **2.2 ms** 크다. client의 시계는 HTTP 요청을 보내기 전부터 재기 때문이다.
- 이 부하에서 queue는 1 ms도 되지 않는다. 동시 8개는 KV(54,784 token)와 `max_num_seqs`에 비해 작아서 요청이 바로 들어간다. TTFT의 대부분은 prefill 구간이다. prefill 구간에는 512 token 계산과, 같은 step에서 함께 도는 다른 요청의 decode가 섞여 있다.

## 과제 4
- 요청 32개 가운데 **22개**의 가장 긴 ITL이 10 ms를 넘는다. 그 중앙값은 **20.48 ms**로 TPOT 중앙값 3.76 ms의 5배를 넘는다. 값은 11.8 ms 근처와 29~36 ms 근처에 모인다. 다른 요청의 prefill(512 token)이 decode 사이에 낀 step으로 읽을 수 있다.
- server의 ITL histogram에서 10 ms를 넘는 표본은 2,016개 가운데 **34개**(1.7%)다. p99 보간값은 **24.83 ms**로, 1% 남짓한 표본이 p99를 결정한다.
- 모형에서 3.5 ms 간격 사이에 30 ms 멈춤 하나를 넣으면 TPOT은 **3.92 ms**로 0.42 ms만 늘고, P99 ITL은 **13.57 ms**다. 출력 64 token에서는 멈춤 하나가 TPOT에 거의 남지 않는다. 멈춤은 max ITL과 ITL의 꼬리에 남는다(글 B의 멈춤 표와 같은 결론).
