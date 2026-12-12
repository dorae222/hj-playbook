# 06 과제

답은 `solutions/answers.md`에, 확인하는 코드는 `solutions/check.py`에 있다(`python solutions/check.py`).

## 과제 1. RMSNorm에 평균 빼기를 다시 넣으면
x = (1, 0, 2, 1)에서 평균을 뺀 뒤 RMSNorm을 걸면 무엇이 나올까? LayerNorm(x)와 비교한다.
LayerNorm의 표준편차와, 평균을 뺀 벡터의 RMS는 어떤 관계일까?

## 과제 2. Qwen3의 FFN 너비를 OLMo 2 규칙으로
Qwen3-0.6B(hidden 1,024)의 FFN 너비를 8/3 × hidden을 128의 배수로 올린 값으로 바꾸면 몇이 될까?
layer 하나와 모델 전체의 parameter는 몇 개가 되고, 지금(너비 3,072)보다 몇 개 줄까? 4배 너비 ReLU FFN과 비교하면 몇 배일까?

## 과제 3. eps는 왜 있을까
Qwen3처럼 QK-Norm을 head마다 걸면, 글의 예제에서 '나는'의 Key (4, 0, 0, 0)은 head 2의 두 칸이 (0, 0)이다.
eps 1e-6이 있을 때 정규화한 값과 head 2의 weight는 무엇일까? eps를 0으로 두면 어떻게 될까?
