# step05 과제 답

## 과제 1

| 요청 | 상한 | 찾아볼 hash | 찾는 것 | hit |
|---|---|---|---|---|
| (a) S1~S8 + 1 | 8 | 2 | baa3d12f, c7f36bf7 모두 찾는다 | 8 |
| (b) S5~S8 + S1~S4 + 2 | 9 | 2 | 첫 block이 S5~S8이라 첫 hash부터 없다 | 0 |
| (c) S1~S8 | 7 | 1 | baa3d12f만 찾아본다 | 4 |
| (d) A와 같은 prompt | 9 | 2 | 둘 다 찾는다 | 8 |
| (e) S1~S4 + 다른 4 + S5~S8 | 11 | 2 | 첫 hash는 찾고 둘째 block(다른 4 token)에서 멈춘다 | 4 |

- (b)는 A와 token 8개가 모두 같지만 순서가 달라 첫 block부터 다르다. hash는 집합이 아니라 처음부터의 사슬이다.
- (c)는 2번이 표에 있는데도 4 token이다. 마지막 token은 logits를 얻으려고 늘 다시 계산하므로 상한이 7이고, 7 // 4 = 1이라 hash 하나만 찾아본다.
- (e)의 셋째 block(S5~S8)은 token이 A의 2번과 같지만, 둘째 hash에서 이미 멈췄고 부모 hash도 달라 셋째 hash는 A의 2번과 다르다.

## 과제 2

hit = floor(min(p, p + q - 1) / b) * b

- p + q - 1은 찾는 길이의 상한이다. 공통 prefix가 상한보다 길면(q = 0일 때) 상한에서 잘린다.
- 그 길이를 block 크기의 배수로 내린다. 꽉 찬 block에만 hash가 붙고, hit은 block 단위로 판정하기 때문이다.
- prefix 341, 질문 20, block 64: min(341, 360) = 341, floor(341 / 64) = 5, hit 320. 21 token을 다시 계산한다.
- 같은 1,024 token prompt를 다시 보내면(q = 0): min(1024, 1023) = 1023, floor(1023 / 64) = 15, hit 960.
- hit = p가 되려면 p가 b의 배수이고 q ≥ 1이어야 한다. 예: prefix 80, block 16, 질문 20이면 80을 모두 찾는다.

`solutions/check.py`는 b = 4, 16, 64, p = 1~139, q = 0~24의 모든 조합에서 이 식과 실제 `KVCacheManager`가 낸 hit이 같은지 본다.

## 과제 3

| A의 salt | B의 salt | B의 hit |
|---|---|---|
| 없음 | team-b | 0 |
| team-b | team-b | 8 |
| team-a | team-b | 0 |
| team-b | 없음 | 0 |

- 같은 salt를 붙인 요청끼리만 cache를 나눠 쓴다. salt가 없는 요청과 salt가 있는 요청도 서로 찾지 못한다.
- B의 첫 hash에 salt가 들어가면 둘째 hash는 그 첫 hash를 부모로 받으므로 함께 바뀌고, 셋째도 마찬가지다. 부모 hash로 이어진 사슬이라 첫 block 하나만 바꿔도 뒤가 모두 바뀐다.
- salt를 모든 block에 넣어도 hit은 같다. hit은 첫 hash부터 찾다가 처음 없는 곳에서 멈추므로, 첫 hash가 갈리면 뒤 block의 hash가 무엇이든 찾아보지 않는다. 실제 vLLM도 `start_token_idx == 0`일 때만 salt를 넣는다.
