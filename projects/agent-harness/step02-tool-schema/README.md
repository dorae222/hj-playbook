# step02. tool 정의와 인자 검사: 모델이 보는 글자, 실행 전의 관문

모델은 tool을 함수로 보지 않는다. tool 정의는 chat template을 거쳐 system 글자가 되고, 모델은 `<tool_call>` 글자를 생성하며, 서빙 쪽 parser가 그 글자를 다시 `tool_calls`로 바꾼다.
이 단계는 그 한 바퀴를 Qwen3 template과 vLLM hermes parser를 Python으로 다시 써서 따라간다. 그리고 tool을 실행하기 전에 JSON Schema로 인자를 검사하는 관문을 loop에 넣는다.

## 배우는 것
- tool 정의는 prompt의 글자다. 날씨 예제에서 질문만 렌더하면 23 token, tool 하나를 넣으면 204 token이다. tool 설명이 181 token을 더한다.
- 모델의 출력은 `<tool_call>{"name": ..., "arguments": ...}</tool_call>` 글자다. parser가 없으면 이 글자가 그대로 답이 된다. 다른 형식(harmony)의 글자도 hermes parser는 읽지 못하고 답으로 넘긴다.
- hermes parser는 전부 아니면 전무다. `<tool_call>` 가운데 하나라도 JSON이 깨지면 전체가 답 글자가 된다.
- 실행 전 관문 셋: 없는 tool 이름, schema에 맞지 않는 인자, 실행 중 예외. 셋 다 오류 메시지로 목록에 붙어 모델이 다음 호출에서 고칠 수 있다.
- 엄격한 schema(enum, `additionalProperties: false`)는 prompt를 키우지만 틀린 인자가 함수에 닿기 전에 막는다. 라벨 예제에서 엄격한 쪽은 세 호출에 1101 token, 느슨한 쪽은 904 token이다.
- 늘 예외를 던지는 tool은 고칠 길이 없어 `max_turns`에서 끊긴다.

## 준비
- 앞 단계: step01(agent loop). 이 단계의 `mini_agent`는 step01을 복사해 고친 것이다.
- 실행 환경: [CPU]. 저장소 루트에서 `uv sync`를 한 번 돌린다. 기본 묶음(core)만 쓴다.
- 모델: 글에 적힌 Qwen3-0.6B의 생성 글자를 그대로 돌려주는 가짜 모델. 네트워크와 GPU가 필요 없다.
- token 수: Qwen3 tokenizer로 미리 잰 값을 `../data/tokens.json`에 두고 읽는다(렌더한 글자의 sha256 앞 16자가 열쇠). 다시 재는 법은 `../tools/measure_tokens.py`의 docstring에 있다.
- 선택: Qwen3 tokenizer 파일이 있으면 `QWEN3_TOKENIZER=<폴더> uv run --with transformers==5.9.0 --with tokenizers==0.22.2 --with jinja2 pytest tests/test_tokenizer_optional.py`로 template과 token 표를 실제 tokenizer와 견준다.

## 돌리기
이 폴더에서 돌린다.

```bash
cd projects/agent-harness/step02-tool-schema
uv run python -m mini_agent weather                  # 날씨 예제 한 바퀴: 204/42, 304/52
uv run python -m mini_agent weather --show-prompt    # 모델이 실제로 읽는 글자
uv run python -m mini_agent weather --parser none    # parser 없이: tool_call 글자가 답이 된다
uv run python -m mini_agent weather --harmony        # 다른 형식의 출력: hermes parser가 읽지 못한다
uv run python -m mini_agent labels                   # 틀린 라벨 값, 엄격한 schema: 292/376/433
uv run python -m mini_agent labels --loose           # 같은 실수, 느슨한 schema: 243/302/359
uv run python -m mini_agent labels --script bad_key  # 틀린 인자 이름(bad_name: 틀린 tool 이름)
uv run python -m mini_agent broken                   # 늘 예외를 던지는 tool: max_turns=3에서 멈춘다
uv run python -m mini_agent order                    # step01의 주문 예제, order_id에 schema를 붙임
uv run pytest                                        # 글의 숫자를 지키는 테스트
uv run python -m solutions.check                     # 과제 답 확인
uv run jupyter lab walkthrough.ipynb                 # 단계별 실습
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `mini_agent/schema.py` `validate` | JSON Schema의 작은 부분(type, enum, required, additionalProperties, items). bool은 integer가 아니다 |
| 2 | `mini_agent/tools.py` `Tool.to_openai`, `execute` | 관문 셋의 순서: 이름 → 인자 → 실행. 오류 글자는 모두 `is_error` 메시지가 된다 |
| 3 | `mini_agent/hermes.py` `render_qwen3` | Qwen3 chat template을 Python으로 옮긴 것. tools 블록, `<tool_response>` 묶기, 빈 think 블록 |
| 4 | `mini_agent/hermes.py` `parse_hermes` | vLLM hermes parser의 정규식과 전부 아니면 전무 규칙 |
| 5 | `mini_agent/tokens.py` `TokenTable` | 렌더한 글자의 token 수를 표에서 찾는다. 표에 없으면 재는 법을 알려 주며 멈춘다 |
| 6 | `mini_agent/served.py` `ServedLLM` | template → 생성 글자 → parser. 서빙 엔진이 하는 일을 한 함수에 모았다 |
| 7 | `mini_agent/weather.py` `run_weather` | 글의 날씨 예제. 생성 글자는 글에 적힌 그대로다 |
| 8 | `mini_agent/labels.py` `run_label`, `run_broken` | 라벨 예제의 세 실수(값, 인자 이름, tool 이름)와 늘 실패하는 tool |

## 바꿔 보기
- `labels.py`의 `LABEL_SCHEMA`에서 `enum`을 빼면: prompt는 몇 token 줄고, 틀린 값은 어디에서 걸릴까?
- `weather.py`의 `WEATHER_SCHEMA`에 `unit` 인자(enum celsius, fahrenheit)를 더하면: 첫 prompt는 몇 token이 될까? 표에 없는 글자라 `TokenTable`이 멈추면 `AH_RECORD_TOKENS`로 글자를 모은 뒤 `measure_tokens.py`로 잰다.
- `first_calls()`의 두 번째 호출 JSON에서 닫는 괄호 하나를 빼면: `parse_hermes`는 첫 번째 호출도 버린다. 호출마다 따로 읽는 parser(과제 3)와 견준다.

## 예상 결과
`uv run python -m mini_agent weather`:

```
[weather parser=hermes] LLM 호출 2번, tool 실행 2번, 실패 0번
  LLM 1번째 호출  입력 204  생성 42
    tool get_weather({'city': 'Seoul'}) -> {"city": "Seoul", "temp": 22, "unit": "celsius"}
    tool get_weather({'city': 'Tokyo'}) -> {"city": "Tokyo", "temp": 18, "unit": "celsius"}
  LLM 2번째 호출  입력 304  생성 52
  답: 서울의 현재 기온은 22°C이며, 도쿄의 현재 기온은 18°C입니다. 따라서 서울과 도쿄의 기온 차이는 22°C - 18°C = 4°C입니다.
```

`uv run python -m mini_agent labels`:

```
[labels bad_value strict] LLM 호출 3번, tool 실행 2번, 실패 1번
  LLM 1번째 호출  입력 292  생성 0
    tool label_glossary({'label': '코스피'}) -> Error: invalid arguments for label_glossary: label: '코스피' is not one of ['IT과학', '경제', '사회', '생활문화', '세계', '스포츠', '정치']
  LLM 2번째 호출  입력 376  생성 0
    tool label_glossary({'label': '경제'}) -> 기업, 금융, 증권, 부동산, 물가와 경기를 다룬다.
  LLM 3번째 호출  입력 433  생성 0
  답: 경제
  함수가 실제로 받은 인자: [{'label': '경제'}]
```

- 질문 11 token, tools 없이 23, tools를 넣고 204(+181). 첫 생성은 `<|im_end|>`까지 42, 두 번째 생성은 52.
- `--parser none`은 tool을 한 번도 실행하지 않고 `<tool_call>` 글자를 답으로 낸다. `--harmony`도 tool 실행 0번이다.
- 라벨 예제: 엄격한 schema 292, 376, 433(합 1101), 느슨한 schema 243, 302, 359(합 904). 차이는 첫 호출 49, 다음 두 호출 74씩이다. 느슨한 쪽은 함수가 '코스피'를 받는다.
- `broken`: 234, 302, 370을 읽고 `max_turns=3`에서 멈춘다. 오류는 매번 같은 `Execution error in broken_tool: RuntimeError: ...`다.
- `uv run pytest`: 72 passed, 2 skipped(실제 tokenizer가 있어야 도는 테스트).

## 더 읽기
- 블로그 글: 「Tool Calling은 모델 안에서 어떤 글자로 오갈까?」, 「ReAct에서 도구가 예외를 던지면 그 예외는 어디로 갈까?」 ([blog.dorae222.com](https://blog.dorae222.com))
- vLLM v0.34.0, Tool Calling 문서: https://github.com/vllm-project/vllm/blob/v0.34.0/docs/features/tool_calling.md
- vLLM v0.34.0, hermes tool parser: https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/tool_parsers/hermes_tool_parser.py
- Qwen3-0.6B 모델 카드와 chat template: https://huggingface.co/Qwen/Qwen3-0.6B
- DSPy 3.3.0, ReAct 모듈(tool 예외를 글자로 돌려주는 곳): https://github.com/stanfordnlp/dspy/blob/3.3.0/dspy/predict/react.py
- OpenAI, Function calling 안내(strict mode와 JSON Schema): https://platform.openai.com/docs/guides/function-calling
- JSON Schema, Understanding JSON Schema: https://json-schema.org/understand-json-schema
- Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models", ICLR 2023: https://arxiv.org/abs/2210.03629
