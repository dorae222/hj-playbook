# 03 과제

답은 `solutions/answers.md`에, 확인하는 코드는 `solutions/check.py`에 있다(`python solutions/check.py`).

## 과제 1. √d로 나누지 않으면
글의 예제에서 score를 √4로 나누지 않고 내적 그대로 softmax에 넣으면 '싶다'의 weight와 출력은 어떻게 될까?
나눌 때(0.3112, 0.1888, …)와 비교해 weight 분포는 더 고르게 될까, 더 쏠리게 될까? Qwen3처럼 head_dim이 128이면 나누는 값은 얼마일까?

## 과제 2. 모든 칸이 가려진 행
mask가 어떤 행의 네 칸을 모두 가리면(예: padding만 있는 행) 그 행의 weight는 무엇이 될까?
가린 칸에 −∞를 더할 때와 float64의 가장 작은 수(`np.finfo(np.float64).min`)를 더할 때를 비교한다.

## 과제 3. Query head는 어느 KV head를 읽나
Qwen3-0.6B는 Query head 16개, Key·Value head 8개다. Query head 5의 weight를 다시 계산하려면 KV head 몇 번을 써야 할까?
`h // 2`와 `h % 8` 가운데 어느 쪽이 맞는지, 틀린 쪽을 쓰면 weight 차이가 얼마나 나는지 layer 0에서 확인한다.
