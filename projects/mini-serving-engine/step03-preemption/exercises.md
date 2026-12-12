# step03 과제

답은 `solutions/answers.md`에, 답을 확인하는 코드는 `solutions/check.py`에 있다(`uv run python -m solutions.check`).

## 과제 1. block 수를 바꾸면 누가 누구를 내보낼까
글의 예제(budget 8, block 하나에 token 4개)에서 block 수를 8, 9, 10, 11, 12로 바꿔 본다.
돌리기 전에 먼저 손으로 풀어 본다. step 4가 끝난 뒤의 block 지도 `ABABCCCD`에 빈 block이 몇 개 붙는지에서 시작해,
running 목록 A B C D가 차례로 block 하나씩을 원할 때 "running 목록 맨 뒤를 꺼낸다"는 규칙만 따른다.
step 5에 일어나는 선점(원한 요청 → 나간 요청)과 버린 KV token 수를 표로 만들고 코드로 확인한다.

## 과제 2. 재계산은 몇 step이 걸릴까
prompt 16,384 token에 출력 1,000 token을 쓴 요청 하나가 선점됐고, 돌려준 block을 다른 요청이 모두 가져갔다고 하자.
다시 들어오면 token 17,384개를 다시 계산한다. 다음 두 경우의 step 수와 마지막 조각을 식으로 먼저 구하고
`recompute_chunks`로 확인한다.
- budget 8192, 함께 도는 decode 요청 0개
- budget 4096, 함께 도는 decode 요청 100개

## 과제 3. 돌려준 block이 남아 있다면
block 11개에서는 step 5에 D가 스스로 나간다. step 6이 끝난 뒤 빈 block 줄을 보면 D가 돌려준 block 하나가
아무에게도 가지 않고 남아 있다.
- 그 block은 몇 번이고, 그 안의 Key·Value는 D의 어느 위치의 값과 같을까? `model_runner.kv_cache`로 확인한다.
- 이 단계의 D는 step 6에 token 몇 개를 계산할까? 그 block을 다시 쓸 수 있다면 몇 개만 계산하면 될까?
