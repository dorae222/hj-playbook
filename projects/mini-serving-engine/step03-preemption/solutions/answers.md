# step03 과제 답

## 과제 1
step 4 뒤에 A·B·C·D는 block 2·2·3·1개를 들고 있고(8개), 남은 block이 빈 block이다. step 5에는 넷 모두 새 block이 하나씩 필요하다.

| block | 빈 block | step 5 선점 | 버린 KV token | step 5 나눔 |
|---|---|---|---|---|
| 8 | 0 | A→D, B→C | 4 + 12 = 16 | A1 B1 |
| 9 | 1 | B→D, C→C | 4 + 12 = 16 | A1 B1 |
| 10 | 2 | C→D | 4 | A1 B1 C1 |
| 11 | 3 | D→D | 4 | A1 B1 C1 |
| 12 | 4 | 없음 | 0 | A1 B1 C1 D1 |

- block 8개: A가 원할 때 빈 block이 없어 맨 뒤 D를 꺼낸다(D의 block 1개를 A가 받는다). B가 원할 때 맨 뒤는 C다. C는 block 3개를 돌려주고 B가 하나를 받는다. running에는 A, B만 남는다.
- block 9개: A는 빈 block을 받는다. B가 원할 때 D를 꺼내 그 block을 받는다. C가 원할 때 맨 뒤는 C 자신이라 C가 나가고 running 보기를 멈춘다.
- block 11개: C까지 빈 block을 받고, D가 원할 때 맨 뒤가 D 자신이다.
- 어느 경우든 고르는 식에 "곧 끝날 요청"은 없다. 출력 6개째를 내고 끝날 A도 선점 대상에서 빠지지 않는다(block 8개에서는 A가 원하는 쪽이었을 뿐이다).

## 과제 2
마지막 조각 앞의 step마다 받는 수는 budget - decode 요청 수다.

- budget 8192, decode 0개: ceil(17,384 / 8,192) = 3 step, 조각 8,192 · 8,192 · 1,000.
- budget 4096, decode 100개: 한 step에 3,996. ceil(17,384 / 3,996) = 5 step, 마지막 17,384 - 4 × 3,996 = 1,400.

같은 요청이 처음 답을 쓸 때는 출력 1,000개에 1,000 step이 들었다. 재계산은 prompt와 출력을 한꺼번에 prefill처럼 계산하므로 step 수가 훨씬 적다. 이 숫자는 이 요청 하나의 값이다.

## 과제 3
- 남은 block은 7번이다. step 2에 D가 처음 받은 block이고, D의 위치 0~3(prompt 3 token과 첫 출력 1 token)의 Key·Value가 그대로 들어 있다. step 6에 D가 다시 계산해 block 8에 적은 위치 0~3의 값과 같다.
- block 11개에서는 D가 스스로 나가 아무도 block을 꺼내지 않았고, 이어 A가 끝나며 돌려준 block 3개가 빈 줄의 앞에 섰다. step 6의 D는 그 앞의 block 8, 2를 받았으므로 block 7은 남았다.
- 이 단계의 D는 step 6에 5개를 모두 다시 계산한다. block 7을 다시 쓸 수 있다면 꽉 찬 block 하나(token 4개)를 건너뛰고 1개만 계산하면 된다.
- 재계산의 양을 바꾸는 것은 돌려준 block이 다른 요청에게 넘어가지 않고 남아 있는지다. block 10개에서는 D의 block 7을 C가 바로 가져가 남지 않았다.
- 꽉 찬 block의 내용을 기억해 다시 쓰는 것이 prefix caching이다. 다음 단계(step04)에서 더한다.
