# lesson 07 과제

답은 `solutions/answers.md`에 있고, 답을 확인하는 코드는 `solutions/check.py`에 있다(`uv run python -m solutions.check`).

## 과제 1. block 수를 바꾸면
글 A의 요청 4개(A, B, C, D)를 block 3개부터 10개까지 돌린다. goodput 조건은 글 A와 같이 TTFT 50 ms, TPOT 25 ms다.
- preemption이 사라지는 가장 적은 block 수는 몇일까? 그때 네 요청이 함께 쥐는 block은 몇 개일까?
- block 5개에서는 밀려나는 요청이 D가 아니라 C다. 왜 그럴까? `scheduled_steps`로 D가 언제 들어왔는지 본다.
- block 3개와 4개에서도 preemption은 한 번이다. 그런데 goodput은 block 6개보다 훨씬 낮다. 어느 지표가 나빠졌을까?

`uv run python run.py --blocks 3 4 5 6 7 8`로 표를 본다.

## 과제 2. bucket 경계가 성기면
GPU 기록의 E2EL은 32개 모두 284~313 ms다. server의 histogram 기본 경계는 0.3초, 0.5초, 0.8초, …다.
- `/metrics` 두 장의 차이로 E2EL의 p50과 p99를 `histogram_quantile()`로 구하고 client의 실제 분위와 견준다.
- 경계를 0.25, 0.275, 0.3, 0.325, 0.35초로 촘촘하게 바꾸면(`P.bucketize`) 분위는 어떻게 될까?
- `vllm:request_queue_time_seconds`의 평균(`P.hist_mean`)과 p50 보간값을 견준다. 왜 이렇게 크게 다를까?

## 과제 3. server 구간으로 나누기
글 A는 server가 요청 하나를 queue, prefill, decode, inference 구간으로 나눈다고 설명한다. GPU 기록의 histogram 평균으로 이 구간을 구한다.
- `vllm:request_{queue,prefill,decode,inference}_time_seconds`의 평균은 얼마일까? inference = prefill + decode가 맞을까?
- server의 TTFT 평균에서 queue와 prefill을 빼면, E2EL 평균에서 queue와 inference를 빼면 무엇이 남을까?
- client 평균과 server 평균의 차이(TTFT, E2EL)는 몇 ms일까?

## 과제 4. 멈춤은 어디에 남나
글 B의 멈춤 표는 40 ms 멈춤 하나가 출력이 길수록 TPOT에서 옅어진다고 보인다. GPU 기록의 요청은 출력이 64 token이다.
- 요청별 가장 긴 ITL(`max_itl_ms`)이 10 ms를 넘는 요청은 몇 개일까? 그 중앙값을 TPOT 중앙값(3.76 ms)과 견준다.
- server의 ITL histogram에서 10 ms를 넘는 표본은 몇 개일까? p99 보간값은 얼마일까?
- `P.one_stall(64, base_ms=3.5, stall_ms=30.0)`으로 멈춤 하나의 모형을 만들어 TPOT과 P99 ITL을 구한다.
