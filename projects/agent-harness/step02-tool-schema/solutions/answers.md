# step02 과제 답

확인 코드: 단계 폴더에서 `python -m solutions.check`.

## 과제 1. 검사의 값은 prompt에서 치른다

| tool | 1번째 호출 | 2번째 호출 | 3번째 호출 | 합 |
|---|---:|---:|---:|---:|
| strict | 292 | 376 | 433 | 1101 |
| loose | 243 | 302 | 359 | 904 |

첫 호출에서 strict가 49 token 길다. 두 prompt는 tool 정의의 `parameters`만 다르다. strict에는 라벨 일곱 개의
`enum`, `required`, `additionalProperties: false`가 들어가고, loose에는 `{"type": "object", "additionalProperties": true}`만 들어간다.

둘째와 셋째 호출의 차이는 74 token으로 더 벌어진다. 첫 호출의 오류 observation이 목록에 남는데, strict의 오류 문장은
후보 일곱 개를 모두 적어서 loose의 `ValueError` 한 줄보다 25 token 길다. 세 호출을 합하면 strict가 197 token을 더 쓴다.

그 대신 strict는 함수 앞에서 멈춘다. loose에서는 "코스피"가 함수까지 가서 함수가 두 번 불렸고, strict에서는 고친 "경제" 한 번만 불렸다.
함수가 돈을 내는 외부 API이거나 되돌릴 수 없는 일을 한다면 이 차이가 token보다 크다. 모델이 고칠 때 볼 정보(후보 목록)도 오류 문장에 들어 있다.

## 과제 2. 범위 검사 더하기

`validate_range`는 먼저 `validate`를 부르고, 타입이 맞을 때만 범위를 본다. object면 properties를 따라 내려간다.

- `{"order_id": 0}` → `["order_id: 0 is less than minimum 1"]`
- `{"order_id": 1042}` → `[]`

타입이 틀린 값(예: `"0"`)에 범위를 보면 글자와 수를 비교하다 `TypeError`가 난다. 그래서 순서가 중요하다.

## 과제 3. 블록 하나가 깨지면

`parse_hermes`는 호출 0개, content는 글자 전체(160자)를 돌려준다. 정규식으로 찾은 블록을 한 번에 `json.loads`하는 목록 식이
하나의 `JSONDecodeError`로 통째로 실패하고, except 분기가 글자 전체를 content로 돌려주기 때문이다(vLLM `Hermes2ProToolParser`와 같다).

agent loop에서는 tool_calls가 없으니 이 글자가 답이 된다. 사용자는 `<tool_call>` 태그가 섞인 글자를 받고, 서울 조회도 하지 않는다.

`parse_each`는 서울 호출 하나만 돌려준다. 위험은 이렇다. 모델은 두 도시를 물었는데 agent는 한 도시의 결과만 받고, 도쿄 호출이 사라진 것을
모델도 모른다. 답이 그럴듯한 반쪽이 될 수 있다. 버린 블록이 있으면 오류 observation으로 알려 주는 편이 안전하다.
