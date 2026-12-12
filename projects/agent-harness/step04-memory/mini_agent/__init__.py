"""mini_agent step04: 세션 안의 목록(working memory)과 세션 밖의 메모리 파일.

step03까지의 run은 호출 한 번이 끝나면 아무것도 남기지 않았다. 모델도 호출 사이에 아무것도 들고 있지 않다.
대화가 이어지는 것처럼 보이는 까닭은 프로그램이 앞 메시지를 모두 다시 보내기 때문이다. step04는 이것을
token 수로 보이고, 두 가지 한계를 다룬다.
- 세션 안: 목록이 context window 한도를 넘으면 오래된 턴을 뺀다(truncation). 빼기 전에 요약을 남길 수도
  있다(compaction). 요약은 호출이 한 번 더 든다.
- 세션 밖: 세션이 끝나면 목록은 버려진다. 다음 세션에 넘기려면 파일에 적어 두었다가 다시 넣어야 한다.
  CoALA를 따라 있었던 일(episodic), 알게 된 사실(semantic), 일하는 방법(procedural)을 나눠 적고 나눠 꺼낸다.

step03에서 바뀐 파일: 없다. step03의 정책과 승인은 그대로 있다.
새 파일:
- session.py       두 세션의 대화(3월 2일, 3월 9일)와 목록을 다시 보내는 ChatSession
- window.py        메시지별 token, 한도 100에서 truncation과 compaction, 실제 한도에 드는 턴 수
- memory.py        메모리 항목, JSON Lines 파일, 세 층을 뽑고 꺼내는 규칙
- two_sessions.py  S1에서 메모리를 적고 S2를 세 방식(나눠 둔 메모리, 통째로, 없음)으로 여는 비교

짝이 되는 글:
- 「Agent는 왜 지난 세션의 일을 모를까?」
- 「episodic, semantic, procedural 메모리는 Agent에서 각각 무엇일까?」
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
