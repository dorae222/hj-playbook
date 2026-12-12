# step04 과제 답

## 과제 1
"A 끝" 뒤의 줄은 `[3, 빈 block들, 2, 1]`이다. 빈 block은 block 수 N에서 null block과 A의 block 셋을 뺀 N - 4개다.
C는 22 token이라 block 6개를 줄의 앞에서 꺼낸다. 3번과 빈 block을 합친 N - 3개를 넘는 만큼 2번, 1번 차례로 닿는다.

| block 수 | A 끝 뒤 줄 | C가 내보낸 block | C 끝 뒤 줄 | B hit | B가 내보낸 block |
|---|---|---|---|---|---|
| 7 | 3 4 5 6 2 1 | 2, 1 | 1 2 6 5 4 3 | 0 | 2, 6, 5 |
| 8 | 3 4 5 6 7 2 1 | 2 | 2 1 7 6 5 4 3 | 4 | 7, 6 |
| 9 | 3 4 5 6 7 8 2 1 | 없음 | 8 2 1 7 6 5 4 3 | 8 | 7 |
| 10 | 3 4 5 6 7 8 9 2 1 | 없음 | 8 9 2 1 7 6 5 4 3 | 8 | 없음 |

C 끝 뒤 줄의 맨 앞은 C의 마지막 block(2 token만 차서 hash가 없다)이다. 그 뒤로 C가 꺼내지 않은 block, C의 hash가 있는 block이 끝 block부터 선다. B가 내보낸 block은 모두 C의 hash가 있던 block이다.

- block 7개: C가 1번까지 가져가 system prompt의 block이 하나도 남지 않는다. B는 0 token을 찾고 14개를 모두 계산한다.
- block 8개: 글의 예제다. C가 2번만 가져가 B는 1번에서 4 token을 찾는다.
- block 9개 이상: C가 2번에 닿지 않아 B는 system prompt 8 token을 모두 찾는다. block 10개면 B가 꺼내는 block 2개가 모두 hash 없는 빈 block이라 아무것도 내보내지 않는다.
- 정확한 줄은 `uv run python -m mini_engine --blocks N`으로 본다.

## 과제 2
C가 줄의 앞에서 꺼낼 수 있는 "system prompt가 아닌" block은 3번과 빈 block을 합친 N - 3개다.

- k ≤ N - 3: 2번과 1번이 모두 남는다. B hit 8.
- k = N - 2: 2번만 가져간다. B hit 4.
- k = N - 1: 2번과 1번을 모두 가져간다. B hit 0.

N = 8이면 N - 3 = 5이므로 c ≤ 20이면 8, 21~24(k = 6)면 4, 25~28(k = 7)이면 0이다. 줄의 순서가 `[3, ..., 2, 1]`인 것은 A가 끝 block부터 돌려줬기 때문이다. 앞 block부터 돌려줬다면 줄이 `[3, ..., 1, 2]`라 k = N - 2에서 1번이 나가고 hit은 곧바로 0이 된다.

## 과제 3
| 때 | 꺼낸 block | 내보낸 block | hit token | 그 뒤의 줄 |
|---|---|---|---|---|
| A 도착 | 1 2 3 | | 0 | 4 5 6 7 |
| A 끝 | | | | 3 4 5 6 7 2 1 |
| B 도착 | 3 4 | | 8 | 5 6 7 |
| B 끝 | | | | 4 5 6 7 3 2 1 |
| C 도착 | 4 5 6 7 3 2 | 3 2 | 0 | 1 |
| C 끝 | | | | 2 1 3 7 6 5 4 |
| A 도착 | 2 3 | 3 | 4 | 7 6 5 4 |

- B는 1번, 2번에서 system prompt 8 token을 찾고 block 3, 4를 새로 받는다. B의 block table은 [1, 2, 3, 4]다.
- B가 끝나면 끝 block부터 4, 3, 2, 1 차례로 돌아온다. 4번은 B의 질문 마지막 2 token이라 hash가 없어 줄 앞에, 3번(B의 token 8~11, hash 있음), 2번, 1번은 줄 뒤에 선다.
- C는 block 6개를 꺼내며 3번(B의 hash)과 2번(system prompt 둘째 block의 hash)을 내보낸다.
- 마지막 A는 1번에서 4 token만 찾고 6개를 계산한다. A의 첫 block hash는 1번에 남아 있지만 둘째 block hash는 2번과 함께 지워졌다. 앞 block부터 찾다가 처음 없는 곳에서 멈추므로 4 token이다. C가 3번과 2번을 내보낸 까닭은 B가 끝 block부터 돌려줘 줄이 `[4, 5, 6, 7, 3, 2, 1]`이었고, C가 꺼낸 6개가 2번까지 닿았기 때문이다.
