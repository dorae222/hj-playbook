# step04. 메모리: 세션 안의 목록과 세션 밖의 파일

step03까지의 run은 끝나면 아무것도 남기지 않았다. 모델도 호출 사이에 아무것도 들고 있지 않다.
같은 세션 안에서 대화가 이어지는 것처럼 보이는 까닭은 프로그램이 호출마다 앞 메시지를 모두 다시 보내기 때문이다.
이 단계는 그 목록을 token 수로 따라간다. 목록이 한도를 넘으면 무엇을 빼는지, 세션이 끝나 목록이 버려지면
다음 세션에 무엇을 넘기는지를 본다. 넘길 것은 CoALA의 구분을 따라 있었던 일(episodic), 알게 된 사실(semantic),
일하는 방법(procedural)으로 나눠 파일에 적고, 꺼낼 때도 나눠 꺼낸다.

## 배우는 것
- 3월 2일 세션(S1)의 세 호출은 입력이 37, 75, 113 token으로 자란다. 호출마다 system과 앞 메시지 전부를 다시 보내므로 세 호출에 읽는 입력은 합 225 token이다.
- 3월 9일 새 세션(S2)의 첫 입력은 system과 새 질문뿐인 45 token이다. '고양이 두 마리'는 입력 어디에도 없다. 모델이 잊은 것이 아니라 프로그램이 넣지 않은 것이다.
- 설명용 한도 100에서 셋째 호출(113)은 넘친다. 가장 오래된 턴을 빼면(truncation) 한도에 들지만 '마포구'를 잃는다. 앞 턴을 한 줄로 요약해 system에 붙이면(compaction) 93 token에 두 사실이 다 남는다. 대신 요약 호출이 한 번(입력 64 token) 더 든다.
- 메시지별 token을 더해 빼는 셈(글의 72)과 실제로 자른 목록을 렌더한 값(76)은 4 token 다르다. Qwen3 template이 마지막 질문 뒤의 assistant에만 빈 생각 블록을 붙이기 때문이다. 이 단계는 두 값을 모두 테스트로 지킨다.
- Qwen3-8B의 한도(40,960 token, 그 가운데 입력 자리 8,192)에는 이 대화가 217턴(입력 자리), 1,091턴(전부)까지 들어간다. 한도가 넉넉해도 새 세션은 지난 세션을 모른다.
- S1이 끝나면 메모리 파일에 episodic 4개(175 token), semantic 2개(19 token), procedural 1개(20 token)가 남는다. 쌓이는 속도가 다르다.
- S2를 나눠 둔 메모리로 열면 세 호출의 입력은 104, 207, 195 token이다. S1을 통째로 붙이면 213, 251, 304, 아무것도 없으면 45, 83, 136이다. procedural과 semantic은 매번, episodic은 지난 일을 묻는 둘째 호출에만 기록 하나(셋째 턴)가 들어간다.

## 준비
- 앞 단계: step03(정책과 승인). 이 단계의 `mini_agent`는 step03을 복사해 파일 넷을 더한 것이다. step03의 파일은 바꾸지 않았다.
- 실행 환경: [CPU]. 저장소 루트에서 `uv sync`를 한 번 돌린다. 기본 묶음(core)만 쓴다.
- 모델: 두 세션의 질문마다 정해 둔 응답을 내는 가짜 모델. 응답 문장과 메모리 문장은 설명을 위해 정한 것이고 모델의 출력이 아니다.
- token 수: Qwen3-8B의 tokenizer와 chat template(`enable_thinking=False`)으로 미리 잰 값을 `../data/tokens.json`에서 읽는다.
- 메모리 파일은 JSON Lines 하나다. 예제와 테스트는 임시 폴더에 쓰고 지운다.

## 돌리기
이 폴더에서 돌린다.

```bash
cd projects/agent-harness/step04-memory
uv run python -m mini_agent session      # S1 세 호출과 S2 첫 호출의 입력 token
uv run python -m mini_agent window       # 한도 100에서 truncation과 compaction
uv run python -m mini_agent fit          # Qwen3-8B의 한도에 드는 턴 수
uv run python -m mini_agent memory       # 메모리 세 층과 S2를 여는 세 방식
uv run pytest                            # 글의 숫자를 지키는 테스트
uv run python -m solutions.check         # 과제 답 확인
uv run jupyter lab walkthrough.ipynb     # 단계별 실습
```

## 코드 읽는 순서
| 순서 | 파일·함수 | 볼 것 |
|---|---|---|
| 1 | `mini_agent/session.py` `ChatSession.say` | 사용자 말을 붙이고 head와 hist 전체를 보낸다. 모델은 목록만 받는다 |
| 2 | `mini_agent/window.py` `message_costs`, `estimate_without_turns` | 앞뒤 렌더의 차이로 메시지 하나의 token을 센다. 생각 블록 4 token이 어디에 붙는지 docstring을 본다 |
| 3 | `mini_agent/window.py` `truncate_oldest`, `compact_oldest` | system과 마지막 질문은 두고 앞 턴부터 뺀다. compaction은 뺄 턴을 요약 모델에 한 번 보낸다 |
| 4 | `mini_agent/window.py` `mean_turn_cost`, `turns_that_fit` | 글의 턴 평균 37.5와 217, 1091턴 |
| 5 | `mini_agent/memory.py` `items_for_turn`, `MemoryFile` | 턴마다 episodic 하나, 사실과 방법은 규칙에 걸릴 때만. 파일에 한 줄씩 붙인다 |
| 6 | `mini_agent/memory.py` `recall_episodes`, `system_text`, `layered_head` | episodic은 "지난번"이 있을 때만 2-gram이 많이 겹치는 기록 하나를 꺼낸다. 나머지 둘은 늘 system에 들어간다 |
| 7 | `mini_agent/two_sessions.py` `compare_s2` | S1을 돌며 파일에 적고, 파일을 다시 읽어 S2를 세 방식으로 돈다 |

## 바꿔 보기
- `window.py`의 `DEMO_WINDOW`를 70으로 줄이면: truncation은 턴 둘을 다 빼고 '두 마리'도 잃는다. compaction은 `keep_turns=1`이라 둘째 턴이 남는데 한도를 넘는가?
- `memory.py`의 `PAST_CUES`에 "그때"를 더하면: 과제 2의 "그때 그 가게 이름 다시 알려 줘."가 어느 턴의 기록을 꺼내는가? 가게를 추천한 셋째 턴이 아니라 넷째 턴을 꺼낸다. 노트북 5장에서 겹친 2-gram을 보고 까닭을 찾는다.
- `EXTRACT_RULES`에서 procedural 줄을 지우면: S2 셋째 질문의 입력에 "두 곳까지만"이 빠진다. 가짜 모델은 그래도 두 곳을 답한다. 실제 모델이라면 무엇이 달라질지 생각한다.
- `two_sessions.py`의 S2를 S1 대화의 네 턴 대신 두 턴만 붙여 열어 보면: 첫 호출은 몇 token이 줄고 무엇을 잃는가?
- 새 글자가 생겨 `MissingTokenCount`가 나면: `AH_RECORD_TOKENS=<파일>`을 두고 같은 명령을 돌려 글자를 모으고, 트랙 폴더에서 `../tools/measure_tokens.py --add <파일>`로 잰다. 기록 모드에서는 모르는 글자가 0 token이라 자르는 위치가 달라질 수 있으므로, 새 글자가 더 나오지 않을 때까지 되풀이한다.

## 예상 결과
`uv run python -m mini_agent session`:

```
세션 호출 메시지수 입력token '마포구' '두 마리'
S1 1 2 37 True False
S1 2 4 75 True True
S1 3 6 113 True True
S2 1 2 45 False False
S1 세 호출 입력 합: 225
메시지별 token(앞뒤 렌더 차이): [16, 14, 27, 11, 23, 15], generation prompt 7
```

`uv run python -m mini_agent window`:

```
설명용 한도: 100
글의 셈(메시지별 수를 더함): 첫 턴을 빼면 72
[truncation] 113 -> 76, 뺀 턴 ['나는 서울 마포구에 살아.']
  자른 뒤 '마포구' False, '두 마리' True
[compaction] 113 -> 93, 뺀 턴 ['나는 서울 마포구에 살아.'], 요약 호출 1번(입력 64)
  자른 뒤 '마포구' True, '두 마리' True
```

`uv run python -m mini_agent memory`:

```
== S1이 끝난 뒤 메모리 파일의 항목
episodic   4개, 적은 턴 [1, 2, 3, 4], token [38, 36, 57, 44] 합 175
semantic   2개, 적은 턴 [1, 2], token [8, 11] 합 19
procedural 1개, 적은 턴 [4], token [20] 합 20

== S2 호출마다의 입력 token
호출 질문 | 넣은 메모리 | layered | whole | none
1 우리 집 고양이가 몇 마리라고 했지? | procedural, semantic | 104 | 213 | 45
2 지난번에 추천해 준 동네 가게가 어디였지? | procedural, semantic, episodic [3] | 207 | 251 | 83
3 그럼 고양이 모래 살 곳 추천해 줘. | procedural, semantic | 195 | 304 | 136
```

- `fit`: system과 generation prompt 23 token, 턴 평균 37.5 token, 입력 자리 8,192에 217턴, 40,960 전부에 1,091턴.
- 글은 truncation 뒤를 메시지별 셈으로 72 token이라고 적었다. 실제로 자른 목록을 렌더하면 76 token이고 뺀 턴은 37 token이다(글은 41). 합계 113과 턴 평균 37.5에는 이 차이가 없다.
- `uv run pytest`: 130 passed, 2 skipped(실제 tokenizer가 있어야 도는 테스트).

## 더 읽기
- 블로그 글: 「Agent는 왜 지난 세션의 일을 모를까?」, 「episodic, semantic, procedural 메모리는 Agent에서 각각 무엇일까?」 ([blog.dorae222.com](https://blog.dorae222.com))
- Sumers, Yao, Narasimhan, Griffiths, "Cognitive Architectures for Language Agents", TMLR 2024: https://arxiv.org/abs/2309.02427
- Packer et al., "MemGPT: Towards LLMs as Operating Systems", 2023(한도를 넘을 때 요약해 밀어내는 방식): https://arxiv.org/abs/2310.08560
- Anthropic, Context windows(Claude API 문서): https://docs.claude.com/en/docs/build-with-claude/context-windows
- Anthropic, Using the Messages API(대화는 매번 전체를 보낸다): https://docs.claude.com/en/docs/build-with-claude/working-with-messages
- Qwen3-8B model card와 config.json(`max_position_embeddings` 40,960): https://huggingface.co/Qwen/Qwen3-8B
- LangMem Conceptual Guide, Types of Memory: https://langchain-ai.github.io/langmem/concepts/conceptual_guide/
- 이 단계가 다루지 않은 것: 긴 입력에서 중간의 정보를 놓치는 현상과, 저장한 기록을 vector 검색으로 찾는 방법. Liu et al., "Lost in the Middle", 2023: https://arxiv.org/abs/2307.03172
