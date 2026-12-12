"""mini_agent step03: tool 실행 전에 정책을 보고, 위험한 호출은 사람에게 묻는다.

step02의 관문은 인자가 schema에 맞는지만 봤다. 인자가 맞아도 실행하면 안 되는 호출이 있다.
step03은 두 겹을 더한다.
- 정책: tool마다 allow, ask, deny. 인자를 보고 막는 guard(받는 사람 도메인 허용 목록 같은)가 먼저다.
- 승인: ask인 호출이 나오면 run은 실행하지 않고 interrupt로 끝난다. 사람의 답은 다음 run 입력의
  resume으로 온다. 답이 빠진 resume은 run을 시작하기 전에 막는다.
그리고 run 한 번이 화면에 어떤 이벤트로 가는지(AG-UI)를 만든다. 사람이 승인하려면 먼저 봐야 한다.

step02에서 바뀐 파일:
- loop.py      run_agent가 policy를 받는다. ask면 interrupt로 멈춘다. resume_agent를 더했다
- tools.py     실패 메시지를 만드는 _error를 error_result로 열었다(정책의 거절 메시지도 같은 꼴)
새 파일:
- approval.py  Policy, guard, Interrupt, resume 검사
- agui.py      AG-UI 이벤트, SSE 바이트 수, JSON Patch 적용, 화면 쪽(Screen)
- mail.py      글의 회의 요약 메일 예제(회의록에 숨은 x@evil.example)

짝이 되는 글: 「AG-UI에서 agent의 실행 한 번은 어떤 이벤트로 화면에 올까?」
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
