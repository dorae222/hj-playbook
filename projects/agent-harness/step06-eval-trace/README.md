# step06. 평가와 trace: 기대한 호출, 답 점수, pass^k

step05까지는 agent를 돌리고 결과를 눈으로 봤다. 이 단계는 실행을 trace 줄로 남기고, 그 줄만 읽어 채점한다.
한 번 돌린 결과는 ADK의 eval처럼 기대한 tool 호출과 답에 견준다. 점수가 무엇을 보고 무엇을 놓치는지 다섯 경우로 확인한다.
같은 과제를 여러 번 돌린 결과는 pass^k로 센다. 성공률이 같아도 실패가 어디에 몰렸는지에 따라 믿을 만한 정도가 다르다.
끝으로 같은 trace를 실제 모델(OpenAI 호환 서버의 Qwen3-0.6B)로 한 번 남기고, GPU 없이 다시 채점한다.

## 배우는 것
- trace: 모델 호출마다 `chat`, 도구 실행마다 `execute_tool`, 끝에 `invoke_agent` 한 줄을 JSONL로 남긴다. 이름과 속성(`gen_ai.usage.input_tokens`, `gen_ai.tool.call.arguments` 등)은 OpenTelemetry GenAI semantic conventions를 따랐다. 평가는 이 줄에서 tool 호출 목록과 답을 꺼낸다.
- ADK의 기본 기준은 tool 호출 점수 1.0, 답 점수 0.8이다. "서울 날씨 알려줘"의 다섯 경우를 채점하면 통과는 A(같은 호출, 말만 다름)와 E(호출은 맞고 답이 틀림)다. B(인자 `seoul`), C(앞에 `get_location`), D(tool 없음)는 떨어진다. 답 점수는 다섯 경우 모두 1.000이다.
- 답 점수(ROUGE-1)의 tokenizer는 글자를 소문자로 바꾼 뒤 영문자와 숫자 말고는 모두 지운다. 한국어 답 셋은 모두 `['18']`만 남는다. 그래서 틀린 답 E도 1.000이다. 영어 답은 뜻이 같아도 0.750, 틀린 답은 0.615로 둘 다 0.8 아래다.
- 세 턴 대화의 둘째 턴만 `busan`으로 부르면 턴별 점수가 [1, 0, 1], 평균 0.667로 떨어진다. 점수는 턴마다 매기고 평균을 낸다.
- 과제 4개를 8번씩 돌린 두 agent가 모두 16번 성공해도 A(4, 4, 4, 4)의 pass^k는 0.5, 0.2143, 0.0714, 0.0143, 그 뒤 0으로 떨어지고 B(8, 8, 0, 0)는 0.5에 머문다. pass@k는 거꾸로 A가 1까지 오른다. τ-bench의 pass^1 0.612로 모든 과제가 같다고 치면 pass^8은 0.0197이다.
- 수정안을 agent의 말로 받으면(자기 판정 gate) median 함수가 2/4에서 4/4까지 갔다가 다시 2/4로 돌아온다. test 통과 수가 늘 때만 받으면(test gate) 4/4에 머문다.
- 실제 모델 Qwen3-0.6B로 과제 4개 x 8번을 돌리면 서울 질문만 8번 모두 맞고 나머지 셋은 8번 모두 틀린다. pass^k는 k와 상관없이 0.25다. 서울 질문의 첫 호출 입력 263 token은 이 단계가 Qwen3 chat template으로 잰 값과 같다.

## 준비
- 앞 단계: step05(계획과 반성). 이 단계의 `mini_agent`는 step05를 복사해 파일 여덟을 더한 것이다. step05의 파일 가운데 명령 목록(`__main__.py`)과 `__init__.py`의 설명만 바꿨다.
- 실행 환경: 채점과 노트북은 [CPU]. 저장소 루트에서 `uv sync`를 한 번 돌린다. 기본 묶음(core)만 쓴다.
- 실제 모델 모드만 [GPU 24GB]다. OpenAI 호환 서버(vLLM 등)가 tool call parser를 켜고 떠 있어야 하고, `openai` 패키지가 필요하다(`../DEPENDENCIES.md`). 돌린 기록은 `logs/served_trials.jsonl`에 있으므로 GPU가 없어도 채점은 다시 돈다.
- 모델: 기본은 규칙으로 답하는 가짜 모델이다. 경우 A~E는 대본대로 tool을 부르고 답한다. 대본은 짝 글의 표와 같다. 입력 token은 Qwen3 chat template으로 미리 잰 표(`../data/tokens.json`)에서 읽는다.

## 돌리기
이 폴더에서 돌린다.

```bash
cd projects/agent-harness/step06-eval-trace
uv run python -m mini_agent trace          # 경우 C의 trace 여섯 줄
uv run python -m mini_agent cases          # 다섯 경우 x 세 비교 방식의 점수와 통과
uv run python -m mini_agent rouge          # ROUGE tokenizer가 남기는 낱말과 영어 답의 ROUGE-1
uv run python -m mini_agent turns          # 세 턴 대화의 턴별 점수
uv run python -m mini_agent passk          # agent A, B의 pass^k와 pass@k 표
uv run python -m mini_agent gates          # 자기 판정 gate와 test gate의 cycle 여섯
uv run python -m mini_agent served-score   # logs/의 실제 모델 trace를 다시 채점
uv run pytest                              # 글의 숫자를 지키는 테스트
uv run python -m solutions.check           # 과제 답 확인
uv run jupyter lab walkthrough.ipynb       # 단계별 실습
```

실제 모델로 다시 돌리려면 GPU가 있는 곳에서 서버를 띄운다(모델은 8B 이하로 고른다).

```bash
vllm serve Qwen/Qwen3-0.6B --max-model-len 8192 \
  --enable-auto-tool-choice --tool-call-parser hermes --port 8000
uv run --with openai==3.68.0 python -m mini_agent served \
  --base-url http://localhost:8000/v1 --model Qwen/Qwen3-0.6B --trials 8 --out logs/served_trials.jsonl
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `mini_agent/trace.py` `trace_run` | RunResult 하나를 줄로 바꾸는 차례. 줄마다 run_id가 붙어 파일 하나에 여러 실행을 이어 적는다 |
| 2 | `mini_agent/trace.py` `tool_uses`, `final_answer` | 채점은 RunResult가 아니라 trace에서 시작한다. 실패한 호출도 tool 호출 목록에 든다 |
| 3 | `evalsets/weather.evalset.json`, `mini_agent/evalset.py` | ADK EvalSet 꼴. 질문, 기대한 호출, 기대한 답이 턴마다 있다 |
| 4 | `mini_agent/scoring.py` `trajectory_match` | EXACT는 리스트 비교, IN_ORDER는 부분 수열, ANY_ORDER는 개수까지 세는 부분 집합 |
| 5 | `mini_agent/scoring.py` `rouge_tokens`, `rouge1`, `score_case` | 한국어가 지워지는 줄. 턴 수가 다르면 채점하지 않는 까닭 |
| 6 | `mini_agent/weather_eval.py` `scripted_llm`, `run_turns` | 경우 A~E와 세 턴 대화의 대본. 턴이 바뀌어도 대화 기록은 이어진다 |
| 7 | `mini_agent/passk.py` | pass^k = C(c, k) / C(n, k), pass@k = 1 - C(n - c, k) / C(n, k) |
| 8 | `mini_agent/gates.py` `run_loop` | gate만 바꾸고 같은 수정안 여섯 개를 넣는다 |
| 9 | `mini_agent/openai_compat.py`, `mini_agent/served_eval.py` | 가짜 모델 자리에 실제 모델을 끼우고, 돌리기와 채점을 나눈다 |

## 바꿔 보기
- `weather_eval.py`의 `CITY_SCHEMA`에 `"enum": ["Seoul", "Busan", "Daegu"]`를 넣으면: 경우 B의 `seoul`은 schema 검사에서 막혀 모델에게 오류가 간다(step02). 가짜 모델은 대본대로 답하므로 점수는 그대로다. 실제 모델이라면 다음 호출에서 `Seoul`로 고칠 기회를 얻는다. 실제 모델 기록의 `get_weather(city=부산)` 여섯 번도 같은 방법으로 막을 수 있는가?
- `scoring.py`의 `DEFAULT_CRITERIA`에서 답 점수 기준을 1.0으로 올리면: 한국어 답은 모두 `['18']`이라 다섯 경우의 통과가 바뀌지 않는다. 기준을 올려도 tokenizer가 지운 것은 되살아나지 않는다.
- 경우 E의 답을 "부산은 21도, 맑음입니다."로 바꾸면: 남는 낱말이 `['21']`이라 답 점수 0이 되고 실패한다. 숫자가 다를 때만 잡힌다.
- prompt에 들어가는 글자(schema, system 문구, 질문)를 바꿔 `MissingTokenCount`가 나면: step05처럼 `AH_RECORD_TOKENS=<파일>`을 두고 같은 명령을 돌려 글자를 모으고, 트랙 폴더에서 `../tools/measure_tokens.py --add <파일>`로 잰다. 점수는 token 수를 쓰지 않으므로 기록 모드에서 바로 볼 수 있다(모르는 글자는 0 token으로 적힌다).
- `passk.py`의 `AGENT_A`를 (5, 5, 3, 3)으로 바꾸면: 합은 16 그대로이고 pass^2는 몇이 되는가? 과제 2의 C, D와 견준다.
- `gates.py`의 `test_gate`를 `candidate >= deployed`로 바꾸면: cycle 3의 fix3을 받고, 그 뒤는 그대로다. test 셋으로 돌리면 무엇이 달라지는지는 과제 3에서 본다.

## 예상 결과
`uv run python -m mini_agent cases`:

```
ADK 기본 기준: {'tool_trajectory_avg_score': 1.0, 'response_match_score': 0.8}
경우                           EXACT IN_ORDER ANY_ORDER      답  기본 기준으로
A 같은 호출, 말만 다름                 1.0      1.0       1.0  1.000  통과
B 인자 소문자 seoul                 0.0      0.0       0.0  1.000  실패
C 앞에 get_location 한 번 더        0.0      1.0       1.0  1.000  실패
D tool 없이 답만                   0.0      0.0       0.0  1.000  실패
E tool은 맞고 틀린 답                1.0      1.0       1.0  1.000  통과
```

`uv run python -m mini_agent rouge`의 끝 두 줄과 `turns`의 끝 줄:

```
영어 ROUGE-1  P=0.667 R=0.857 F=0.750  <- It is 18 degrees in Seoul, partly cloudy now.
영어 ROUGE-1  P=0.667 R=0.571 F=0.615  <- Busan is 18 degrees and sunny.
턴별 점수: [1.0, 0.0, 1.0]  평균: 0.667 FAILED
```

`uv run python -m mini_agent passk`의 앞 다섯 줄과 끝 줄:

```
 k | pass^k A  pass^k B | pass@k A  pass@k B
 1 |   0.5000    0.5000 |   0.5000    0.5000
 2 |   0.2143    0.5000 |   0.7857    0.5000
 3 |   0.0714    0.5000 |   0.9286    0.5000
 4 |   0.0143    0.5000 |   0.9857    0.5000
모든 과제가 0.612라면 pass^8 = 0.612^8 = 0.0197
```

`uv run python -m mini_agent gates`의 cycle 4~6:

```
== 자기 판정 gate ==
  cycle 4: 수정안 통과 3/4 (변화 -1)  받음  -> 배포된 함수 통과 3/4
  cycle 5: 수정안 통과 2/4 (변화 -1)  받음  -> 배포된 함수 통과 2/4
  cycle 6: 수정안 통과 2/4 (변화 +0)  받음  -> 배포된 함수 통과 2/4
== test gate ==
  cycle 4: 수정안 통과 3/4 (변화 -1)  거절  -> 배포된 함수 통과 4/4
  cycle 5: 수정안 통과 2/4 (변화 -2)  거절  -> 배포된 함수 통과 4/4
  cycle 6: 수정안 통과 2/4 (변화 -2)  거절  -> 배포된 함수 통과 4/4
```

`uv run python -m mini_agent served-score`(24GB GPU 한 장, vLLM 0.34.0, Qwen3-0.6B로 남긴 기록. 환경은 `logs/README.md`):

```
t1: OOOOOOOO  성공 8/8  (tool 8, 답 8)
t2: xxxxxxxx  성공 0/8  (tool 0, 답 0)
t3: xxxxxxxx  성공 0/8  (tool 0, 답 0)
t4: xxxxxxxx  성공 0/8  (tool 0, 답 0)
pass^k: k=1 0.2500  k=2 0.2500  k=4 0.2500  k=8 0.2500
```

## 더 읽기
- 블로그 글: 「ADK eval을 통과하면 에이전트가 제대로 답했다고 할 수 있을까?」, 「성공률이 같은 두 agent는 똑같이 믿고 맡길 수 있을까?」 ([blog.dorae222.com](https://blog.dorae222.com))
- 이어 읽을 글: 「Agent가 스스로 채점하면 왜 제자리를 맴돌까?」(`gates.py`의 median 예제)
- ADK 문서 Evaluate, 평가 기준: https://google.github.io/adk-docs/evaluate/ , https://google.github.io/adk-docs/evaluate/criteria/
- ROUGE tokenizer(google-research rouge-score): https://github.com/google-research/google-research/blob/master/rouge/tokenize.py
- OpenTelemetry GenAI semantic conventions(span): https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-spans/
- Yao et al., "τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains", 2024: https://arxiv.org/abs/2406.12045
- Chen et al., "Evaluating Large Language Models Trained on Code"(pass@k 추정식), 2021: https://arxiv.org/abs/2107.03374
- vLLM tool calling: https://docs.vllm.ai/en/v0.34.0/features/tool_calling.html
