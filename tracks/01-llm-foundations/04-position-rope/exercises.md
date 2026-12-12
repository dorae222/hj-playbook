# 04 과제

답은 `solutions/answers.md`에, 확인하는 코드는 `solutions/check.py`에 있다(`python solutions/check.py`).

## 과제 1. base를 키우면
장난감 예제(d = 4)의 base를 10000에서 500000으로 키우면 둘째 쌍의 파장은 몇 token이 될까?
학습 길이 256 안에서 둘째 쌍이 보는 가장 큰 각도와, 거리 2(위치 3과 1)와 거리 1000(위치 1003과 3)의 RoPE 점수는 어떻게 바뀔까?
Qwen3가 base를 1,000,000으로 둔 까닭과 이어서 생각해 본다.

## 과제 2. Value도 돌리면
RoPE는 Query와 Key만 돌린다. 'the dog bites man'(Query = Key = Value = 입력)에서 q, k만 돌릴 때와 Value까지 돌릴 때,
네 token의 위치를 모두 5칸 뒤로 옮기면(위치 0..3 → 5..8) attention weight와 출력은 각각 바뀔까?

## 과제 3. 위치 0의 token
위치 0에서 RoPE의 회전 각도는 모두 0이다. Qwen3-0.6B에서 첫 token의 q, k는 RoPE 직전과 직후가 같을까?
`capture_pre_rope`와 `capture_attention`으로 28 layer를 모두 확인한다.
