# agent-harness

모델을 부르고, 모델이 고른 tool을 돌리고, 결과를 메시지 목록에 붙여 다시 묻는 agent loop를 여섯 단계로 키운다. step01은 loop 하나만 둔다. step06에 이르면 그 둘레에 tool 인자 검사, 정책과 사람의 승인, 세션 밖의 메모리, 계획과 반성, trace와 평가가 차례로 붙는다. 모델 자리에는 정해 둔 대본대로 답하는 가짜 모델(`FakeLLM`)을 두어 GPU 없이 같은 결과가 나온다. 단계마다 블로그 글 한두 편과 짝을 이루고, 글에 나온 숫자는 그 단계의 테스트가 assert로 지킨다. 실제 모델로 tool calling을 돌린 기록은 step06에 하나 있다.

출처는 논문(ReAct, ReWOO, Plan-and-Solve, Reflexion, CoALA, τ-bench)과 공식 명세·문서(OpenAI Chat Completions, vLLM tool calling, Qwen3 chat template, JSON Schema, AG-UI 1.0, OpenTelemetry GenAI, ADK evaluate)다. 특정 제품의 동작을 따라 만들지 않았다.

## 목차

- [구조](#구조)
- [단계](#단계)
- [돌리기](#돌리기)
- [여섯 단계 비교](#여섯-단계-비교)
- [모델과 token 수](#모델과-token-수)
- [줄인 것](#줄인-것)

## 구조

loop는 step01에서 만들고 step03까지만 고친다. step04부터의 메모리, 계획, 평가는 loop를 고치지 않고 loop 밖에 붙는다.

```mermaid
flowchart LR
    msgs["메시지 목록<br/>messages.py"] --> llm["모델 호출<br/>llm.py FakeLLM<br/>openai_compat.py(step06)"]
    llm -->|tool_calls| gate["실행 전 관문<br/>schema.py(step02)<br/>approval.py(step03)"]
    gate -->|허용| tool["tool 실행<br/>tools.py"]
    gate -.->|물음| intr["interrupt, resume<br/>agui.py(step03)"]
    tool -->|결과 붙이기| msgs
    llm -->|답| stop["멈춤<br/>답 또는 max_turns"]
    mem["메모리 파일<br/>memory.py(step04)"] -.->|system에 넣기| msgs
    plan["계획, 반성<br/>plan.py, reflexion.py(step05)"] -.->|loop를 감싼다| llm
    stop -.-> trace["trace, 채점<br/>trace.py, scoring.py, passk.py(step06)"]
```

loop 한 번은 `모델 호출 → (tool_calls가 있으면) 관문 → tool 실행 → 결과 붙이기 → 다시 모델 호출`이다. 모델이 tool 없이 글자만 내거나 호출 수가 `max_turns`에 닿으면 멈춘다. 모델은 상태가 없으므로 호출마다 목록 전체를 다시 읽고, 그래서 입력 token은 호출마다 는다. 이 수를 단계마다 따라가는 것이 이 프로젝트의 주된 잣대다.

## 단계

각 단계 폴더는 앞 단계 폴더를 복사해 키운다. `diff -r step03-approval step04-memory`처럼 이웃한 두 폴더를 비교하면 그 단계에서 더해진 것만 보인다. 테스트 수는 그 단계 폴더에서 pytest가 모으는 수이고, 앞 단계의 테스트를 모두 포함한다. step02부터는 그 가운데 2개가 Qwen3 tokenizer 파일이 있을 때만 돈다([DEPENDENCIES.md](DEPENDENCIES.md)).

| 단계 | 배우는 것 | 노트북 | 짝이 되는 글 | 환경 | 테스트 |
|---|---|---|---|---|---|
| [step01-agent-loop](step01-agent-loop/) | agent loop의 네 부분(호출, 실행, 붙이기, 멈춤). 같은 문의에서 workflow 380 token, agent 1665 token. `max_turns`가 늘 실패하는 tool을 끊는다. 글자로 도는 ReAct | [walkthrough](step01-agent-loop/walkthrough.ipynb) | Workflow와 Agent는 무엇이 다를까?<br/>ReAct: 생각 사이에 검색을 끼우면 무엇이 달라질까? | [CPU] | 26 |
| [step02-tool-schema](step02-tool-schema/) | tool 정의가 Qwen3 chat template을 거쳐 prompt 글자가 되고(tool 하나에 181 token), 모델의 `<tool_call>` 글자를 hermes parser가 되읽는 길. JSON Schema 인자 검사와 실행 전 관문 셋 | [walkthrough](step02-tool-schema/walkthrough.ipynb) | Tool Calling은 모델 안에서 어떤 글자로 오갈까?<br/>ReAct에서 도구가 예외를 던지면 그 예외는 어디로 갈까? | [CPU] | 74 |
| [step03-approval](step03-approval/) | 정책(allow, ask, deny)과 규칙으로 실행 전에 멈추기. interrupt로 끝난 run을 사람의 답(resume)으로 이어 가기. run 한 번이 AG-UI 이벤트 14개가 되는 과정, snapshot과 delta | [walkthrough](step03-approval/walkthrough.ipynb) | AG-UI에서 agent의 실행 한 번은 어떤 이벤트로 화면에 올까? | [CPU] | 111 |
| [step04-memory](step04-memory/) | 세션 안의 목록이 호출마다 자라는 수(37, 75, 113). 한도를 넘을 때 truncation과 compaction. 세션 밖에 episodic, semantic, procedural로 나눠 적고 나눠 꺼내는 메모리 파일 | [walkthrough](step04-memory/walkthrough.ipynb) | Agent는 왜 지난 세션의 일을 모를까?<br/>episodic, semantic, procedural 메모리는 Agent에서 각각 무엇일까? | [CPU] | 132 |
| [step05-plan-reflect](step05-plan-reflect/) | ReAct(4번 호출, 입력 1250)와 ReWOO(2번, 384)의 token. 품절처럼 계획이 틀렸을 때 Plan-and-Execute의 다시 계획. Reflexion이 실패한 trial에서 남기는 한 줄 | [walkthrough](step05-plan-reflect/walkthrough.ipynb) | 계획을 먼저 세우고 실행하면 무엇이 달라질까? (Plan-and-Solve와 ReWOO)<br/>Agent는 실패한 시도에서 무엇을 남길까? (Reflexion) | [CPU] | 153 |
| [step06-eval-trace](step06-eval-trace/) | 실행을 OpenTelemetry GenAI 이름의 trace 줄로 남기고 그 줄만 읽어 채점하기. ADK식 EvalSet(기대한 호출, ROUGE-1 답 점수). 성공률이 같은 두 agent의 pass^k. 자기 판정 gate와 test gate. 실제 모델(Qwen3-0.6B) trace를 GPU 없이 다시 채점 | [walkthrough](step06-eval-trace/walkthrough.ipynb) | ADK eval을 통과하면 에이전트가 제대로 답했다고 할 수 있을까?<br/>성공률이 같은 두 agent는 똑같이 믿고 맡길 수 있을까? | [CPU], 실제 모델 기록만 [GPU 24GB] | 200 |

단계 폴더 하나에는 `README.md`(배우는 것부터 더 읽기까지 일곱 마디), `mini_agent/`, `tests/`, 실행한 채로 저장한 `walkthrough.ipynb`, `exercises.md`, `solutions/`(`check.py`와 `answers.md`)가 있다. step06에는 실제 모델로 돌린 기록 `logs/`와 EvalSet `evalsets/`가 더 있다.

프로젝트 폴더의 나머지는 여러 단계가 같이 쓴다.

| 경로 | 하는 일 |
|---|---|
| `conftest.py` | 테스트 파일을 모을 때마다 그 단계의 `mini_agent`를 import 경로 맨 앞에 둔다. 한 번의 pytest로 여섯 단계를 함께 돌릴 수 있다 |
| `ruff.toml` | 저장소 루트의 ruff 설정을 물려받고 `mini_agent`를 first-party로 둔다 |
| `data/tokens.json` | prompt 글자마다 미리 잰 token 수(Qwen3, o200k_base). 열쇠는 글자의 sha256 앞 16자 |
| `data/token_texts.jsonl` | 잰 글자 원문. 이것만 있으면 표를 처음부터 다시 잰다 |
| `tools/measure_tokens.py` | 표를 실제 tokenizer로 다시 재는 도구 |
| `00-overview.ipynb` | 여섯 단계를 차례로 불러 견주는 노트북 |
| `DEPENDENCIES.md` | 선택 작업에 쓰는 묶음과 확인한 버전 |

## 돌리기

저장소 루트에서 의존성을 설치하고 전체 테스트를 돌린다.

```bash
uv sync                      # Python 3.12, CPU, core 묶음
make test                    # ruff check, ruff format --check, projects 아래 pytest 전부
```

이 프로젝트만 돌릴 때는 프로젝트 폴더에서 돌린다.

```bash
cd projects/agent-harness
uv run pytest                # 여섯 단계 696개(그 가운데 10개는 tokenizer가 없으면 건너뜀)
uv run ruff check . && uv run ruff format --check .
```

단계 하나는 그 폴더에서 돌린다. 패키지 이름이 단계마다 모두 `mini_agent`이므로, 그 폴더가 현재 폴더여야 그 단계의 코드가 import된다.

```bash
cd projects/agent-harness/step05-plan-reflect
uv run python -m mini_agent plan          # 글의 예제를 그대로 돌려 숫자를 찍는다
uv run pytest                             # 글의 숫자를 지키는 테스트
uv run python -m solutions.check          # exercises.md 답 확인
uv run jupyter lab walkthrough.ipynb      # 단계별 실습, 그림, 값 바꾸기
```

`python -m mini_agent`가 받는 예제 이름과 옵션은 단계마다 다르다. 각 단계 README의 '돌리기'에 적어 두었다.

실제 모델 모드(step06)는 OpenAI 호환 서버(vLLM 등)가 tool call parser를 켜고 떠 있을 때만 쓴다. 24GB GPU 한 장에서 Qwen3-0.6B로 돌린 기록이 `step06-eval-trace/logs/`에 있고, 노트북과 테스트는 이 기록을 GPU 없이 다시 채점한다. 서버를 띄우는 명령과 환경은 `step06-eval-trace/README.md`와 `logs/README.md`에 있다.

```bash
cd projects/agent-harness/step06-eval-trace
uv run --with openai==3.68.0 python -m mini_agent served --base-url http://localhost:8000/v1 \
  --model Qwen/Qwen3-0.6B --trials 8 --out /tmp/served.jsonl
```

## 여섯 단계 비교

[00-overview.ipynb](00-overview.ipynb)는 프로젝트 폴더에서 연다. 여섯 단계의 `mini_agent`를 차례로 불러 두 가지를 본다.

첫째, step01의 주문 문의 A("주문 1042번이 아직 안 왔어요. 늦었으면 환불해 주세요.")를 여섯 단계에 똑같이 넣는다. 여섯 단계 모두 agent는 3번 호출, 입력 1665 token으로 조회와 환불을 하고, workflow는 380 token이며, 늘 실패하는 tool은 `max_turns=5`에서 2800 token으로 끊긴다. 뒤 단계가 loop에 정책과 interrupt를 더했지만 정책을 주지 않으면 step01과 같게 돈다.

둘째, 단계마다 짝 글이 견준 두 방식을 다시 돌린다.

| 단계 | 견준 것 | 왼쪽 | 오른쪽 | 잣대 |
|---|---|---|---|---|
| step01 | workflow, agent | 380 | 1665 | 입력 token 합(글의 가정 값) |
| step02 | 느슨한 schema, 엄격한 schema | 904 | 1101 | 틀린 라벨 대본의 입력 token 합(Qwen3) |
| step03 | 정책 없음, 규칙 + 물음 | 2 | 1 | 메일이 간 주소 수(숨은 주소 하나를 막음) |
| step04 | 새 세션의 첫 호출: 메모리 없음, 나눠 둔 메모리, 통째 | 45 | 104, 213 | 입력 token(Qwen3) |
| step05 | ReAct, ReWOO | 1250 | 384 | 입력 token 합(o200k_base) |
| step06 | agent A(4,4,4,4), B(8,8,0,0) / 8번 | pass^8 0 | pass^8 0.5 | pass^1은 둘 다 0.5 |

노트북은 끝으로 step01의 실행을 step06의 `trace_run`으로 trace 줄 6개로 바꾸고, 기대한 호출 `get_order(1042) > refund(1042)`와 견준다.

## 모델과 token 수

- 모델: 단계마다 메시지 목록을 읽고 다음 행동을 정하는 규칙 표(`FakeLLM`)를 둔다. 같은 입력이면 같은 답이 나오므로 테스트가 숫자를 그대로 지킨다. step02의 응답 글자는 짝 글에 적힌 Qwen3-0.6B의 생성 글자다. step06은 같은 loop를 OpenAI 호환 client(`openai_compat.py`)로도 돌린다.
- token 수:
  - step01: 짝 글이 정한 가정 값(system과 tool 설명 400, 문의 30 같은)을 상수로 둔다.
  - step02~04, step06: 렌더한 prompt를 Qwen3 tokenizer로 미리 재 둔 표에서 읽는다. 실제 모델 기록에서 vLLM이 센 첫 호출의 입력 263 token이 이 표의 값과 같다.
  - step05: 짝 글처럼 o200k_base로 잰 표를 쓴다.
- 표에 없는 글자를 만나면 `MissingTokenCount`로 멈춘다. 다시 재는 법은 [DEPENDENCIES.md](DEPENDENCIES.md)의 'token 표 다시 재기'에 있다.

## 줄인 것

실제 구현과 다른 곳은 코드에 `# 실제: …` 주석으로 적어 두었다. 큰 것만 모으면 아래와 같다.

- 모델: 실제 모델 대신 규칙 표가 답한다. 모델이 틀리는 방식(잘못된 인자, 다른 도시 이름)은 대본으로 넣는다. 실제 모델이 어떻게 틀리는지는 step06의 기록 하나로만 본다.
- 서빙: chat template과 hermes parser는 Python으로 옮긴 것이다. 실제 서버의 streaming, 동시 요청, 다른 parser(harmony 등)는 다루지 않는다. step02는 harmony 글자를 hermes parser가 읽지 못하는 것만 보인다.
- 승인과 화면: AG-UI는 공식 Python 패키지를 쓰지 않고 이벤트를 dict로 만든다. HTTP 연결과 SSE 전송은 없고, 이벤트 하나의 SSE 바이트 수를 세는 함수와 이벤트를 받아 화면 상태를 고치는 `Screen`만 둔다.
- 메모리: JSON Lines 파일 하나다. vector 검색과 embedding은 없고 지난 일은 두 글자 조각(bigram)이 겹치는지로 찾는다.
- 계획과 반성: ReWOO와 Reflexion은 짝 글의 작은 예제(과일 값, 마트 계산) 하나로만 돈다. 논문의 벤치마크는 돌리지 않는다.
- 평가와 trace: trace는 OpenTelemetry SDK 없이 같은 이름의 속성을 JSON Lines로 적는다. ADK의 평가 기준 가운데 tool 호출 점수와 ROUGE-1 답 점수만 둔다. LLM이 채점하는 기준은 없다.
