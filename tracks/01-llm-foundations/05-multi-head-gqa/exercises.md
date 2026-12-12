# 05 과제

답은 `solutions/answers.md`에, 확인하는 코드는 `solutions/check.py`에 있다(`python solutions/check.py`).

## 과제 1. head 4개로 자르면
글의 예제를 head 4개(d_head = 1)로 자르면 head마다의 weight는 어떻게 될까? '먹었다'의 Query는 (1, 0, 1, 0)이다.
Query 조각이 0인 head는 무엇을 볼까? 이어 붙인 값과 W_O 뒤의 출력도 계산한다.

## 과제 2. MQA로 바꾸면
Qwen3-0.6B 모양에서 KV head를 1개로 줄이면(MQA) token 하나의 cache는 몇 byte일까? 최대 길이 40,960 token 요청 하나는 몇 GB일까?
k_proj와 v_proj의 weight 모양은 어떻게 바뀌고, layer 하나에서 parameter는 몇 개 줄까?

## 과제 3. cache가 weight를 넘는 길이
Qwen3-0.6B(parameter 596,049,920개, BF16)에서 요청 하나의 cache가 weight보다 커지는 길이는 몇 token일까?
요청 8개를 길이 4,096으로 함께 돌리면 cache는 몇 GB일까? 실제 모델로 짧은 문장의 cache를 재서 식이 맞는지 확인한다.
