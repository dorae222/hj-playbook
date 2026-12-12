# 07 과제

답은 `solutions/answers.md`에, 확인하는 코드는 `solutions/check.py`에 있다(`python solutions/check.py`).

## 과제 1. "라면"이 0.9를 넘는 temperature
글의 logits (2.0, 1.5, 0.5, −1.0)에서 T를 얼마나 낮춰야 "라면"의 확률이 0.9를 넘을까? 소수 둘째 자리까지 찾는다.
그 T에서 "라면"과 "치킨"의 확률 비는 몇일까? logit 차이 0.5와 T로 식을 세워 본다.

## 과제 2. top-p를 top-k보다 먼저 걸면
Hugging Face는 temperature → top-k → top-p 순서로 걸고, top-p는 top-k로 남은 것끼리 다시 정규화한 뒤 누적한다.
순서를 바꿔 top-p를 원래 분포에 먼저 걸고 top-k를 나중에 걸면, 글의 분포(T 1, top-k 2, top-p 0.6)에서 남는 token은 몇 개일까?
실제 Qwen3의 "The cat sat down" 다음 분포(T 1, top-k 20, top-p 0.95)에서는 어떻게 될까?

## 과제 3. logits를 모든 위치에 만들면
Qwen3-0.6B(vocab 151,936)에 prompt 32,768 token을 넣고 logits를 모든 위치에 float32로 만들면 몇 byte일까?
bfloat16이면, `logits_to_keep=1`이면 몇 byte일까? 모델 weight(bfloat16, 596,049,920개)와 비교한다.
