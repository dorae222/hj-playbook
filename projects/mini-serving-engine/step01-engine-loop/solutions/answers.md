# step01 과제 답

## 과제 1
prompt를 나누는 데 `ceil(P / B)` step이 들고, 그 마지막 step에서 첫 token이 나온다.
나머지 M - 1개 token은 step마다 하나씩 나온다. 그래서 step 수 = `ceil(P / B) + M - 1`.
P=5000, M=10, B=2048이면 `ceil(5000 / 2048) + 9 = 3 + 9 = 12`.

## 과제 2
budget 1이면 prompt 5 token을 한 개씩 다섯 step에 나눠 계산하고, 다섯째 step에서 첫 token이 나온다.
그 뒤 token 둘이 한 step씩이라 모두 7 step이다(과제 1의 식으로 `ceil(5 / 1) + 3 - 1 = 7`).
step마다 hidden states는 `(1, 1024)`이고, logits는 다섯째 step부터 `(1, 151936)`이다(앞 네 step은 `(0, 151936)`).

## 과제 3
model runner는 자기가 sample한 token을 `CachedRequestState.token_ids`에 붙여 둔다(`sample_tokens` 끝부분).
그래서 scheduler는 몇 번째 위치부터 계산할지(`num_computed_tokens`)만 알려 주면 되고, token id를 다시 보낼 까닭이 없다.
실제 vLLM의 model runner도 sample한 token을 자기 입력 배치에 적어 둔다.
