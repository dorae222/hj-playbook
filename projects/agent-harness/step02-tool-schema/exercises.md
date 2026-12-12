# step02 과제

답은 `solutions/answers.md`에, 답을 확인하는 코드는 `solutions/check.py`에 있다(단계 폴더에서 `python -m solutions.check`).

## 과제 1. 검사의 값은 prompt에서 치른다
헤드라인 분류의 `bad_value` 대본을 strict tool과 loose tool로 한 번씩 돌린다(`run_label("bad_value", strict=...)`).
- 호출마다의 입력 token을 두 줄로 적는다. 첫 호출에서 strict가 얼마나 더 긴가?
- 그 차이는 어디서 오는가? `render_qwen3`로 두 prompt를 만들어 다른 부분을 찾는다.
- 세 호출의 합으로 보면 strict가 몇 token을 더 쓰는가? 그 대신 무엇을 얻는가?

## 과제 2. 범위 검사 더하기
`schema.validate`는 `minimum`과 `maximum`을 보지 않는다. 주문 번호는 1 이상이어야 한다고 하자.
- `validate`를 감싸 정수와 소수의 `minimum`, `maximum`을 함께 검사하는 함수 `validate_range`를 쓴다.
- `{"order_id": 0}`과 `{"order_id": 1042}`를 `{"type": "integer", "minimum": 1}`로 검사한 결과를 적는다.
- 오류 문구는 `order_id: 0 is less than minimum 1` 꼴로 맞춘다.

## 과제 3. 블록 하나가 깨지면
모델이 `<tool_call>` 블록 두 개를 썼는데, 둘째 블록의 JSON만 깨졌다(닫는 중괄호 하나가 빠졌다).
- `parse_hermes`가 돌려주는 tool_calls의 수와 content를 먼저 손으로 적고, 돌려서 맞춘다.
- 첫 블록은 멀쩡한데 왜 하나도 돌려주지 않을까? 그 결과 agent loop에서는 무슨 일이 생기는가?
- 블록마다 따로 읽어 성한 것만 돌려주는 `parse_each`를 쓰고, 이 방식의 위험을 한 줄로 적는다.
