"""mini_agent step06: 평가와 trace.

step05까지는 agent를 돌리고 결과를 눈으로 봤다. step06은 실행을 trace 줄로 남기고, 그 줄만 읽어
채점한다. 같은 trace를 가짜 모델과 실제 모델(OpenAI 호환 서버) 모두에서 남긴다.
- trace: 호출마다 chat, 도구마다 execute_tool, 끝에 invoke_agent 한 줄. 이름은 OpenTelemetry GenAI
  semantic conventions를 따랐다.
- 한 번의 채점: ADK의 EvalSet 꼴로 기대한 tool 호출과 답을 적고, tool 호출 점수(EXACT, IN_ORDER,
  ANY_ORDER)와 답 점수(ROUGE-1)를 낸다. 맞는 답이 떨어지고 틀린 답이 붙는 경우를 다섯 개로 본다.
- 여러 번의 채점: 같은 과제를 n번 돌려 pass^k(k번 모두 성공)와 pass@k(k번 중 한 번이라도)를 낸다.
- gate: 수정안을 받을지 agent의 말로 정하는 것과 test로 정하는 것을 견준다.

새 파일:
- trace.py          TraceEvent, trace_run, JSONL 쓰기와 읽기, trace에서 tool 호출과 답 꺼내기
- evalset.py        ADK EvalSet JSON 읽기(Invocation, EvalCase)
- scoring.py        tool 호출 비교(Match), ROUGE-1, eval case 채점(score_case)
- weather_eval.py   날씨 agent, 경우 A~E와 세 턴 대화의 가짜 모델 대본
- passk.py          pass^k, pass@k와 짝 글의 agent A, B
- gates.py          median 예제의 수정안 여섯 개, 자기 판정 gate와 test gate
- openai_compat.py  OpenAI 호환 서버를 LLM 자리에 끼우는 client
- served_eval.py    실제 모델로 과제 4개 x trial 8번을 돌리고 trace만 읽어 채점

짝이 되는 글:
- 「ADK eval을 통과하면 에이전트가 제대로 답했다고 할 수 있을까?」
- 「성공률이 같은 두 agent는 똑같이 믿고 맡길 수 있을까?」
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
