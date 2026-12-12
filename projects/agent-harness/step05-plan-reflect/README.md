# step05. 계획과 반성: ReWOO, Plan-and-Execute, Reflexion

step04까지의 agent는 도구 결과를 하나 볼 때마다 모델을 다시 불렀다(ReAct). 부를 때마다 지시문과 예시, 지금까지의 기록을 처음부터 다시 넣는다.
이 단계는 같은 질문 "사과 3개와 배 2개를 사면 모두 얼마인가?"를 세 방식으로 풀고 호출 수와 입력 token을 센다.
계획을 먼저 쓰면 호출이 준다. 그 대신 계획에 없던 결과(배 품절)를 만나면 깨진다.
틀린 시도에서 까닭과 다음 계획을 적어 두었다가 다시 풀면(Reflexion) 같은 실수를 피한다. 이때 무엇을 적어 둘지도 token으로 견준다.

## 배우는 것
- ReAct는 이 질문에 모델을 네 번 부르고 입력 266, 296, 324, 364 token, 합 1,250 token을 읽는다. 첫 호출의 머리(지시문·도구 설명·예시·질문) 266 token을 네 번 다시 읽어 입력의 85.1%가 같은 글자다.
- ReWOO는 Planner(238 token)와 Solver(146 token) 두 번만 부른다. 합 384 token으로 ReAct의 3.26분의 1이다. 도구는 Worker가 모델 없이 계획 순서대로 돌리고, 앞 결과는 `#E1`, `#E2` 변수로 가리킨다.
- 과일을 2, 3, 5, 10종으로 늘리면 ReAct는 4/1,250, 5/1,667, 7/2,636, 12/5,780(호출/입력 token), ReWOO는 늘 두 번에 384, 429, 524, 752 token이다. 배율은 3.26, 3.89, 5.03, 7.69배로 벌어진다.
- 배가 품절이면 ReWOO Worker는 `3*1200 + 2*품절`을 계산하지 못하고 멈춘다. Plan-and-Execute는 단계마다 계획을 다시 봐 남은 단계를 고쳐 쓰지만, 단계 셋에 호출이 1 + 3 x (2 + 1) = 10번이다.
- Reflexion: 첫 trial은 품절을 보고 사과 값 3600원만 답해 틀린다(입력 290, 320, 347, 393, 합 1,350). reflection 호출(입력 206, 출력 57)이 까닭과 다음 계획을 적고, 그것을 memory에 넣은 둘째 trial은 시장 가격표에서 배 값을 찾아 8600원을 맞힌다(합 2,259). 모두 10번 호출, 입력 3,815 token이다.
- 둘째 trial의 memory에 무엇을 넣느냐에 따라 입력 합이 1,774(없음), 2,259(reflection 하나, 97 token), 2,619(지난 trial 기록 전체, 169 token), 3,104(둘 다)로 달라진다. 더 읽은 양은 memory token x 호출 수 5다.

## 준비
- 앞 단계: step04(메모리). 이 단계의 `mini_agent`는 step04를 복사해 파일 여섯을 더한 것이다. step04의 파일은 바꾸지 않았다.
- 실행 환경: [CPU]. 저장소 루트에서 `uv sync`를 한 번 돌린다. 기본 묶음(core)만 쓴다.
- 모델: 규칙으로 답하는 가짜 모델. ReAct와 Planner는 prompt의 마지막 질문 줄과 기록을 읽고 정해진 꼴로 답한다. Reflexion의 Actor는 prompt에 reflection이 있는지 보고 두 길 가운데 하나를 간다. 출력 글자는 짝 글에 손으로 적은 출력과 같다. 모델의 실제 출력이 아니다.
- 도구는 실제로 돈다. 가격표는 dict이고 계산기는 덧셈과 곱셈만 계산한다(eval을 쓰지 않는다).
- token 수: 짝 글과 같은 tiktoken `o200k_base`로 미리 잰 값을 `../data/tokens.json`의 `o200k_base` 구역에서 읽는다. step04까지와 달리 chat template 없이 prompt 글자 하나를 센다. 논문의 방식이 그렇기 때문이다.

## 돌리기
이 폴더에서 돌린다.

```bash
cd projects/agent-harness/step05-plan-reflect
uv run python -m mini_agent plan         # 과일 2종 질문의 ReAct 기록과 ReWOO 계획, 호출마다의 token
uv run python -m mini_agent scale        # 과일 2, 3, 5, 10종의 비교 표
uv run python -m mini_agent soldout      # 배가 품절일 때 ReWOO와 Plan-and-Execute
uv run python -m mini_agent reflexion    # trial 두 번과 reflection, memory 네 가지
uv run pytest                            # 글의 숫자를 지키는 테스트
uv run python -m solutions.check         # 과제 답 확인
uv run jupyter lab walkthrough.ipynb     # 단계별 실습
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `mini_agent/prompts.py` | 모델에 넣는 글자 전부. 한 글자만 바꿔도 token 수가 바뀐다 |
| 2 | `mini_agent/textloop.py` `run_text_react` | 호출마다 `head + scratch`를 보낸다. 모델 출력 뒤에 loop가 Observation을 붙인다 |
| 3 | `mini_agent/plan.py` `fruit_actor`, `run_react` | 가짜 모델이 예시의 Observation은 건너뛰고 마지막 질문 뒤만 읽는다 |
| 4 | `mini_agent/plan.py` `fruit_planner`, `worker`, `run_rewoo` | 계획 한 번, 도구는 모델 없이, 답 한 번. `#E1`이 `#E10`을 깨지 않게 바꾸는 방법 |
| 5 | `mini_agent/plan_compare.py` `scale_row`, `sold_out_rewoo`, `run_plan_execute` | 비교 표, 품절에서 멈추는 식, 다시 보기가 남은 계획을 바꾸는 곳(`replan`) |
| 6 | `mini_agent/reflexion.py` `run_reflexion` | Actor, Evaluator(exact match), Self-reflection의 순서와 memory가 들어가는 자리 |
| 7 | `mini_agent/reflexion.py` `compare_memory` | 같은 trial 2 출력에 memory만 바꿔 입력 token을 잰다 |

## 바꿔 보기
- `prompts.py`의 `REACT_EXEMPLAR`를 지우면(빈 글자): ReAct 머리가 줄어 네 호출이 거의 같은 양만큼 준다. 예시 하나가 몇 token이고 네 번 읽으면 얼마인지 센다. 실제 모델은 예시가 없으면 `Action i: Tool[인자]` 꼴을 지키지 못하기 쉽다.
- `shop.py`의 `SHOP_PRICES`에서 배를 `None`으로 바꾸고 `run_react(2, o200k())`를 돌리면: 가짜 ReAct 모델은 품절을 보고도 계획을 바꾸지 않는다. Calculator가 `오류: 3*1200 + 2*품절`을 Observation으로 돌려주고, 모델은 그 글자를 그대로 넣어 `Finish[오류: 3*1200 + 2*품절원]`을 쓴다. 규칙대로만 답하는 모델은 관측을 읽어도 길을 바꾸지 못한다. 실제 모델이라면 Thought 3에서 무엇을 할 수 있을까?
- `plan_compare.py`의 `EXECUTOR_CALLS_PER_STEP`를 1로 줄이면: 단계 셋의 호출은 7번이다. 그래도 ReAct의 4번보다 많다.
- `reflexion.py`의 `REFLEXION_MAX_TRIALS`를 1로 두면: trial 1만 돌고 reflection은 쓰지 않는다. 다음 trial이 없으면 reflection은 쓸 곳이 없다.
- 새 글자가 생겨 `MissingTokenCount`가 나면: `AH_RECORD_TOKENS=<파일>`을 두고 같은 명령을 돌려 글자를 모으고, 트랙 폴더에서 `../tools/measure_tokens.py --add <파일>`로 잰다. 기록 모드에서는 모르는 글자가 0 token이므로, 새 글자가 더 나오지 않을 때까지 되풀이한다.

## 예상 결과
`uv run python -m mini_agent plan`의 끝부분:

```
ReAct 입력 [266, 296, 324, 364] 합 1250 | 출력 [22, 20, 32, 21] 합 95
ReWOO 입력 [238, 146] 합 384 | 출력 [68, 8] 합 76
ReAct가 다시 읽은 머리: 266 x 4 = 1064 (85.1%)
```

`uv run python -m mini_agent scale`:

```
kinds tools        ReAct      ReWOO  ratio
    2     3       4/1250      2/384   3.26
    3     4       5/1667      2/429   3.89
    5     6       7/2636      2/524   5.03
   10    11      12/5780      2/752   7.69
```

`uv run python -m mini_agent soldout`:

```
ReWOO Worker가 계산하지 못한 식: 3*1200 + 2*품절
Plan-and-Execute (가격표 그대로): LLM 호출 10, 답 8600원
...
Plan-and-Execute (배 품절): LLM 호출 10, 답 3600원 (배는 품절)
  사과 한 개 값을 찾는다 -> 1200
  배 한 개 값을 찾는다 -> 품절
  사과 3개 값만 계산하고 배는 품절이라고 알린다 -> 3600
```

`uv run python -m mini_agent reflexion`의 끝부분:

```
LLM 호출 10, 입력 token 3815

memory                   memory token trial 2 input  extra
없음                                  0          1774      0
Reflection 하나                      97          2259    485
지난 trial 기록 전체                    169          2619    845
기록 전체 + Reflection                266          3104   1330
```

- 논문 값: ReWOO Table 2(HotpotQA)의 평균 token은 ReAct 9,795.1, ReWOO 1,986.2로 4.93배, 평균 step은 4.97과 4.45다. 이 예제의 3.26배와 방향이 같다.
- `uv run pytest`: 151 passed, 2 skipped(실제 tokenizer가 있어야 도는 테스트).

## 더 읽기
- 블로그 글: 「계획을 먼저 세우고 실행하면 무엇이 달라질까? (Plan-and-Solve와 ReWOO)」, 「Agent는 실패한 시도에서 무엇을 남길까? (Reflexion)」 ([blog.dorae222.com](https://blog.dorae222.com))
- Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models", ICLR 2023: https://arxiv.org/abs/2210.03629
- Xu et al., "ReWOO: Decoupling Reasoning from Observations for Efficient Augmented Language Models", 2023: https://arxiv.org/abs/2305.18323
- Wang et al., "Plan-and-Solve Prompting", ACL 2023: https://arxiv.org/abs/2305.04091
- LangGraph 튜토리얼 Plan-and-Execute: https://langchain-ai.github.io/langgraph/tutorials/plan-and-execute/plan-and-execute/
- Shinn et al., "Reflexion: Language Agents with Verbal Reinforcement Learning", NeurIPS 2023: https://arxiv.org/abs/2303.11366 , 논문 코드 https://github.com/noahshinn/reflexion
- tiktoken(o200k_base): https://github.com/openai/tiktoken
