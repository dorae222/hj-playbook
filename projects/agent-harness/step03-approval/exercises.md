# step03 과제

답은 `solutions/answers.md`에, 답을 확인하는 코드는 `solutions/check.py`에 있다(단계 폴더에서 `python -m solutions.check`).

## 과제 1. 고쳐서 승인하기
사용자가 승인 창에서 x@evil.example을 지우고 승인하고 싶다고 하자. resume 한 줄의 payload를 `{"approved": true, "arguments": {...}}` 꼴로 넓힌다.
- 멈춘 호출과 resume 한 줄을 받아 tool 메시지를 돌려주는 `approve_with_edits(call, entry, tools)`를 쓴다. 승인이 아니면 `rejected`, 승인이면 고친 인자(없으면 원래 인자)로 실행한다.
- 고친 인자도 schema 검사를 지나야 한다. `execute`를 그대로 쓰면 된다. `{"to": ["team@corp.example"], "subject": "회의 요약"}`으로 고치면 outbox에 무엇이 남는가?
- `{"to": [...], "subject": "...", "cc": ["x@evil.example"]}`처럼 인자를 하나 더 넣어 고치면 무슨 메시지가 나오는가? 사람이 고친 인자를 왜 다시 검사해야 할까?

## 과제 2. 한 차례에 두 호출
모델이 한 응답에서 `send_email`을 두 번 부른다고 하자. 하나는 team@corp.example에게, 하나는 x@evil.example에게 보낸다.
- `mail_rules()`의 첫 줄을 바꿔 두 호출을 내게 하고 `ASK_POLICY`로 돌린다. interrupt는 몇 개이고 id는 무엇인가?
- 첫 interrupt만 승인하고 둘째는 거절하는 resume으로 이어 간다. outbox에는 무엇이 남는가?
- 첫 interrupt에 대한 답만 넣은 resume은 어떻게 되는가? 이 규칙(빠짐없이 답해야 한다)이 없으면 무엇이 위험한가?

## 과제 3. delta가 snapshot보다 작아지는 곳
글의 8번 이벤트(`STATE_DELTA`, 연산 둘)는 160바이트이고 같은 순간의 snapshot은 104바이트다.
- 받는 사람 목록이 team@corp.example 하나에 `user0000@corp.example`, `user0001@corp.example` …을 k명 더 가진 상태라면 snapshot은 몇 바이트인가? k = 0부터 5까지 적는다.
- 같은 두 연산의 delta(160바이트)보다 snapshot이 처음 커지는 k는 얼마인가?
- 받는 사람 한 명이 snapshot을 몇 바이트 늘리는가? 그 수가 주소의 글자 수와 어떻게 이어지는지 적는다.
