"""mini_agent step01: 모델 호출 → tool 실행 → 결과를 붙임 → 멈출지 보는 가장 작은 agent loop.

agent는 모델이 다음 행동을 정하고, 프로그램이 그 행동(tool)을 실행해 결과를 메시지 목록에 붙이는
loop다. 모델은 상태가 없어서 호출마다 목록 전체를 다시 읽는다. 그래서 호출이 늘면 입력 token이
목록 길이만큼 쌓인다. 같은 문의를 순서가 정해진 workflow로 풀면 호출 수와 비용이 미리 정해진다.

- messages.py  메시지 한 줄(role, content, tool_calls)과 tool 호출 하나
- tools.py     tool 하나와, 부른 tool을 실행해 결과 메시지로 바꾸는 execute
- tokens.py    메시지 목록의 입력 token 수. 이 단계는 글의 가정 값을 쓴다
- llm.py       모델 자리. 응답 표로 답하는 결정적인 FakeLLM
- loop.py      run_agent: 답이 나오거나 max_turns에 닿을 때까지 돈다
- workflow.py  분류 → 조회 → 답 작성을 늘 같은 순서로 도는 workflow
- react_text.py 글자로 Thought·Action·Observation을 쌓는 ReAct loop
- scenarios.py 글의 주문 1042번 예제와 긴 작업 예제

짝이 되는 글: 「Workflow와 Agent는 무엇이 다를까?」, 「ReAct: 생각 사이에 검색을 끼우면 무엇이 달라질까?」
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
