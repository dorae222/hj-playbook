# step01. 가장 작은 agent loop: 모델 호출 → tool 실행 → 결과 → 멈춤

모델이 tool을 부르는 동안 프로그램이 그 tool을 돌려 결과를 메시지 목록에 붙이고 다시 묻는다. 모델이 tool 없이 글자만 내면 멈춘다.
같은 쇼핑몰 문의를 순서가 정해진 workflow와 agent로 풀어, 모델 호출 수와 입력 token과 결과를 견준다.

## 배우는 것
- agent loop의 네 부분: 모델 호출, tool 실행, 결과를 목록에 붙이기, 멈춤 조건(답 또는 `max_turns`).
- 모델은 상태가 없어 호출마다 목록 전체를 다시 읽는다. 그래서 n번째 호출의 입력은 앞의 tool 호출과 결과를 모두 담는다.
- workflow(코드가 순서를 정함)와 agent(모델이 정함)의 차이: 문의 A에서 workflow는 입력 token 380으로 환불을 못 하고, agent는 1665로 환불까지 한다.
- tool이 늘 실패하면 agent는 스스로 멈추지 못한다. `max_turns=5`가 2800 token에서 끊는다.
- tool calling API 이전의 ReAct는 같은 loop를 글자(Thought, Action, Observation)로 돌렸다.

## 준비
- 앞 단계: 없음. Python 함수와 dataclass를 읽을 수 있으면 된다.
- 실행 환경: [CPU]. 저장소 루트에서 `uv sync`를 한 번 돌린다. 이 단계는 기본 묶음(core)만 쓴다.
- 모델: 정해진 응답 표로 답하는 가짜 LLM(`FakeLLM`). 네트워크와 GPU가 필요 없다.
- token 수: 글이 정한 가정 값이다(실측이 아니다). system과 tool 설명 400, 사용자 문의 30, tool 호출 25, 조회 결과 120, 환불 결과 60, 실패 결과 40.

## 돌리기
이 폴더에서 돌린다.

```bash
cd projects/agent-harness/step01-agent-loop
uv run python -m mini_agent                 # 문의 A: workflow 380, agent 1665(환불 함)
uv run python -m mini_agent --query B       # 환불을 바라지 않는 문의: agent 1005
uv run python -m mini_agent --timeout       # get_order가 늘 실패: max_turns=5에서 멈춘다(2800)
uv run python -m mini_agent --k             # tool을 k번 부르는 긴 작업(k = 2, 5, 10, 20)
uv run pytest                               # 글의 숫자를 지키는 테스트
uv run python -m solutions.check            # 과제 답 확인
uv run jupyter lab walkthrough.ipynb        # 단계별 실습, 긴 작업 그래프, 값 바꾸기
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `mini_agent/messages.py` `Message`, `ToolCall` | 목록의 한 줄. `to_openai()`가 arguments를 JSON 글자로 바꾼다 |
| 2 | `mini_agent/tools.py` `Tool`, `execute` | tool은 프로그램이 실행한다. 예외는 `is_error` 메시지가 된다 |
| 3 | `mini_agent/tokens.py` `AssumedCost` | 메시지 종류마다 정한 token 수를 더한다 |
| 4 | `mini_agent/llm.py` `FakeLLM`, `Rule` | 응답 표를 위에서부터 보고 맞는 첫 줄의 응답을 낸다 |
| 5 | `mini_agent/loop.py` `run_agent` | loop 전체. 답이면 멈추고, 아니면 tool을 돌려 붙인다. `max_turns`에서 끊는다 |
| 6 | `mini_agent/workflow.py` `run_fixed_workflow` | 분류 → 조회 → 답 작성. 조회는 코드가 부른다 |
| 7 | `mini_agent/scenarios.py` `agent_rules`, `run_long_task` | 글의 주문 1042번 예제와 응답 표, 긴 작업 |
| 8 | `mini_agent/react_text.py` `run_react_text` | 글자 ReAct. `ACTION_RE`로 Action 줄을 읽는다 |

## 바꿔 보기
- `--max-turns 2`: 2번째 호출이 낸 `refund`는 실행되지만 답은 없다. 되돌릴 수 없는 tool을 상한만으로 막을 수 있을까?
- `scenarios.py`의 `TOK_ORDER_RESULT`(120)를 1200으로: 조회 결과가 긴 tool(문서 검색 같은)이면 agent와 workflow의 차이는 몇 배가 될까?
- `agent_rules()`의 셋째 줄에서 `_wants_refund` 조건을 빼면: 문의 B에서도 환불할까? 비용은?

## 예상 결과
`uv run python -m mini_agent`:

```
문의: 주문 1042번이 아직 안 왔어요. 늦었으면 환불해 주세요.
[workflow] LLM 호출 2번, tool 호출 1번, 입력 token 합 380, 환불 안 함
    LLM  1번째 호출  입력 130
    tool get_order(1042)
    LLM  2번째 호출  입력 250
    끝: 주문 1042번은 배송 중이고 5일 늦었습니다.
[agent] LLM 호출 3번, tool 호출 2번, 입력 token 합 1665, 환불 함
    LLM  1번째 호출  입력 430
    tool get_order(1042)
    LLM  2번째 호출  입력 575
    tool refund(1042)
    LLM  3번째 호출  입력 660
    끝: 주문 1042번은 배송 중이고 5일 늦었습니다. 환불을 접수했습니다(R-77).
```

- agent는 workflow의 4.4배(1665 / 380)를 읽는다. 문의 B는 1005로 2.6배다.
- `--timeout`은 430, 495, 560, 625, 690을 읽고(합 2800) `max_turns=5`로 멈춘다.
- `--k`의 표: k = 2, 5, 10, 20에서 입력 token 합은 1725, 4755, 12705, 39480. k = 20의 마지막 호출(3330)은 첫 호출의 7.7배다.
- 글자 ReAct 예제는 prompt가 81자, 346자, 602자로 길어지고 3번째 호출에서 "Arthur's Magazine"으로 답한다.
- `uv run pytest`: 26 passed.

## 더 읽기
- 블로그 글: 「Workflow와 Agent는 무엇이 다를까?」, 「ReAct: 생각 사이에 검색을 끼우면 무엇이 달라질까?」 ([blog.dorae222.com](https://blog.dorae222.com))
- Anthropic, "Building effective agents"(2024-12-19): https://www.anthropic.com/engineering/building-effective-agents
- Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models", ICLR 2023: https://arxiv.org/abs/2210.03629
- OpenAI Agents SDK, Running agents(agent loop와 `max_turns`): https://openai.github.io/openai-agents-python/running_agents/
- OpenAI Chat Completions의 message와 tool_calls 형식: https://platform.openai.com/docs/api-reference/chat/create
