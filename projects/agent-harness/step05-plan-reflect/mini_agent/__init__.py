"""mini_agent step05: 계획(ReWOO, Plan-and-Execute)과 반성(Reflexion).

step04까지의 agent는 도구 결과를 볼 때마다 모델을 다시 불렀다(ReAct). step05는 같은 질문
"사과 3개와 배 2개를 사면 모두 얼마인가?"를 세 방식으로 풀고 호출 수와 입력 token을 견준다.
- 계획을 먼저: ReWOO는 계획을 한 번에 쓰고 도구는 모델 없이 돌린다. 호출이 늘 두 번이다.
  대신 계획에 없던 결과(배 품절)에서 멈춘다. Plan-and-Execute는 단계마다 계획을 다시 봐 이것을 고친다.
- 실패에서 배우기: Reflexion은 틀린 trial의 까닭과 다음 계획을 몇 문장(reflection)으로 적어 다음 trial의
  prompt에 넣는다. 기록 전체를 넣는 것보다 짧고, 다음에 할 일이 적혀 있다.

짝 글이 논문처럼 prompt를 글자 하나로 이어 붙이고 tiktoken o200k_base로 세므로, 이 단계는 chat template
대신 글자 prompt loop(textloop.py)와 o200k_base 표를 쓴다. step04의 파일은 바꾸지 않았다.
새 파일:
- prompts.py       짝 글의 prompt 문구(지시문, 도구 설명, 예시, reflection 머리말)
- shop.py          가격표 도구(Price, Market)와 덧셈·곱셈 계산기, 질문 문장
- textloop.py      글자 prompt로 도는 ReAct loop. 호출마다 입력·출력 token을 적는다
- plan.py          ReAct와 ReWOO(Planner, Worker, Solver)의 가짜 모델과 실행
- plan_compare.py  과일 종류별 비교 표, 품절, Plan-and-Execute의 호출 수, 논문 값
- reflexion.py     Actor, Evaluator, Self-reflection과 memory 네 가지의 비교

짝이 되는 글:
- 「계획을 먼저 세우고 실행하면 무엇이 달라질까? (Plan-and-Solve와 ReWOO)」
- 「Agent는 실패한 시도에서 무엇을 남길까? (Reflexion)」
"""

from mini_agent.llm import LLM, Completion, FakeLLM, Rule
from mini_agent.loop import RunResult, run_agent
from mini_agent.messages import Message, ToolCall
from mini_agent.tools import Tool

__all__ = [
    "LLM",
    "Completion",
    "FakeLLM",
    "Message",
    "Rule",
    "RunResult",
    "Tool",
    "ToolCall",
    "run_agent",
]
