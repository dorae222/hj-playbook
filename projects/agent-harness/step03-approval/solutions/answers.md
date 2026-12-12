# step03 과제 답

확인 코드: 단계 폴더에서 `python -m solutions.check`.

## 과제 1. 고쳐서 승인하기

`approve_with_edits`는 `is_approved`가 아니면 `rejected`를 돌려주고, 승인이면 `payload.arguments`(없으면 원래 인자)로 `execute`를 부른다.

- `{"to": ["team@corp.example"], "subject": "회의 요약"}`으로 고치면 outbox에는 `[{"to": ["team@corp.example"], "subject": "회의 요약"}]` 한 통만 남는다.
- `cc`를 더해 고치면 `Error: invalid arguments for send_email: unexpected argument 'cc'`가 나오고 아무것도 보내지 않는다.

사람이 고친 인자도 모델이 만든 인자와 같은 길로 함수에 닿는다. 승인 화면이 고칠 수 있는 칸을 잘못 열어 두거나 화면 쪽 코드가 값을 덧붙이면, 검사를 건너뛴 인자가 되돌릴 수 없는 tool에 들어간다. 그래서 고친 인자도 schema 관문을 다시 지난다.

## 과제 2. 한 차례에 두 호출

- 호출 둘(c-1, c-2)이 모두 `ask`라서 interrupt도 둘이다. id는 `i-1`, `i-2`다. 두 호출 모두 실행되지 않은 채 run이 멈춘다.
- `i-1`을 승인하고 `i-2`를 거절하면 outbox에는 `[{"to": ["team@corp.example"], "subject": "회의 요약"}]`만 남는다. 거절된 호출에는 `Error: user rejected send_email (interrupt i-2)` 메시지가 붙고, 모델은 마지막 메시지(거절)를 보고 "보내지 않았다"고 답한다.
- `i-1`에 대한 답만 넣으면 `check_resume`이 `답이 없는 interrupt: i-2`로 막는다. 모델은 한 번도 불리지 않는다.

이 규칙이 없으면 답이 없는 호출을 어떻게 다룰지 코드가 정해야 한다. 빠뜨린 것을 승인으로 다루면 사람이 보지 않은 메일이 나간다. 거절로 다루더라도 화면에서 무엇이 빠졌는지 사람이 알 수 없다. 그래서 AG-UI 초안은 열린 interrupt 모두에 답하라고 정하고, 답이 빠진 resume을 받지 않는다.

## 과제 3. delta가 snapshot보다 작아지는 곳

| k | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| snapshot 바이트 | 104 | 128 | 152 | 176 | 200 | 224 |

delta는 160바이트로 그대로다. snapshot이 처음 delta보다 커지는 k는 3이다(176 > 160).

받는 사람 한 명이 24바이트를 더한다. `user0000@corp.example`은 21자이고, JSON에서는 따옴표 둘과 앞 항목 뒤의 쉼표 하나가 붙는다. 21 + 2 + 1 = 24. ASCII 글자라서 글자 수와 바이트 수가 같다. 한글 이름이 들어가면 UTF-8로 한 글자에 3바이트라 더 빨리 커진다.

delta는 바뀐 부분만 보내므로 상태가 커져도 크기가 같다. 상태가 작을 때는 연산 이름과 경로를 적는 값이 커서 snapshot이 더 작다. 화면 쪽 상태가 몇 명 안 되는 목록이면 snapshot을 보내도 손해가 적고, 목록이 길어지면 delta가 이긴다.
