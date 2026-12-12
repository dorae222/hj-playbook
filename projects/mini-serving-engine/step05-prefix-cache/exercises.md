# step05 과제

block 크기는 4 token, system prompt S1~S8은 1001~1008이다. 답은 `solutions/answers.md`에 있고, `uv run python -m solutions.check`로 코드가 같은 답을 내는지 확인한다.

## 과제 1. hash 사슬을 손으로 따라가기

A(S1~S8 + 질문 2 token)만 끝나 cache 표에 A의 hash 둘(baa3d12f, c7f36bf7)이 남아 있다. 다음 요청은 token 몇 개를 찾을까? 코드를 돌리기 전에 hash 사슬과 찾는 길이의 상한으로 먼저 답한다.

| 요청 | token |
|---|---|
| (a) | S1~S8 + 1 token (9 token) |
| (b) | S5~S8 + S1~S4 + 2 token (10 token) |
| (c) | S1~S8 (8 token) |
| (d) | A와 같은 prompt (10 token) |
| (e) | S1~S4 + 다른 4 token + S5~S8 (12 token) |

힌트: hash가 같으려면 처음부터 그 block까지가 모두 같아야 한다. 찾아볼 hash 수는 (token 수 - 1) // 4다.

## 과제 2. hit을 식으로 구하기

길이 p token의 공통 prefix 뒤에 질문 q token이 붙은 요청이 둘 있다. 첫 요청이 끝나 cache에 남은 뒤 둘째 요청이 찾는 token 수를 p, q, block 크기 b로 적는다. q = 0은 같은 prompt를 그대로 다시 보낸 경우다.

- 식으로 prefix 341, 질문 20, block 64의 hit(320)과 같은 1,024 token prompt를 다시 보낼 때 block 64의 hit(960)을 다시 구한다.
- 공통 prefix를 모두 다시 쓰려면(hit = p) p와 q가 어떤 조건을 채워야 할까?

## 과제 3. cache_salt는 어디까지 갈까

A와 B(S1~S8 + 질문 6 token)에 `cache_salt`를 붙여 A를 먼저 끝내고 B가 찾는 token을 본다.

| A의 salt | B의 salt |
|---|---|
| 없음 | team-b |
| team-b | team-b |
| team-a | team-b |
| team-b | 없음 |

- 네 경우의 hit을 먼저 답한다.
- salt는 첫 block의 extra key에만 들어간다. 그런데도 B의 둘째, 셋째 hash까지 바뀌는 까닭은? salt를 모든 block에 넣으면 hit이 달라질까?
