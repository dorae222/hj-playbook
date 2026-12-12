# step04 과제

답은 `solutions/answers.md`에, 답을 확인하는 코드는 `solutions/check.py`에 있다(`uv run python -m solutions.check`).

## 과제 1. block 수를 바꾸면 B는 몇 token을 찾을까
글의 예제(block 하나에 token 4개, A 10, C 22, B 14 token을 A, C, B 순서로)에서 block 수(null block 포함)를 7, 8, 9, 10으로 바꿔 본다.
돌리기 전에 먼저 손으로 풀어 본다. "A 끝" 뒤의 줄은 언제나 `[3, 빈 block들, 2, 1]` 꼴이다. C가 줄의 앞에서 block 6개를 꺼낼 때
2번과 1번까지 닿는지를 센다. 그다음 C가 돌려준 뒤의 줄에서 B가 block을 꺼낼 때 무엇을 내보내는지도 적는다.
B의 hit token 수와 B가 받을 때 내보낸 block을 표로 만들고 코드로 확인한다.

## 과제 2. C의 길이 경계를 식으로
block 수 N(null block 포함)과 C의 prompt 길이 c가 주어지면 B의 hit은 0, 4, 8 token 가운데 하나다.
C가 쓰는 block 수 k = ceil(c / 4)로 B의 hit을 정하는 식을 세운다. N = 8이면 c가 20 이하일 때 8, 21~24일 때 4, 25~28일 때 0이다.
같은 식이 N = 7, 9, 10에서도 맞는지, C가 들어갈 수 있는 모든 길이(c ≤ 4 × (N - 1))에서 코드로 확인한다.

## 과제 3. A, B, C, A 순서라면
block 8개에서 요청을 A, B, C 순서로 넣고 마지막에 A와 같은 prompt를 한 번 더 넣는다.
- B가 들어올 때 찾는 token 수와 B가 받는 block은?
- C가 들어올 때 내보내는 block은 무엇이고, 그 block에는 누구의 hash가 있었나?
- 마지막 A는 token 몇 개를 찾고 몇 개를 계산할까? 같은 prompt라면 처음 A가 채운 block 2개, 곧 8 token을 찾을 수 있을 텐데(마지막 token 하나는 늘 다시 계산하므로 9개까지 찾을 수 있지만 hit은 block 단위다) 그만큼 찾지 못하는 까닭은?
