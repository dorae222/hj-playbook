"""mini_agent step02: tool 정의에 JSON Schema를 붙이고, 모델이 쓴 인자를 실행 전에 검사한다.

모델은 tool 이름과 인자를 글자로 쓴다. 그 글자는 틀릴 수 있다. step02는 두 쪽을 더한다.
- 앞쪽: tool 정의가 chat template을 지나 prompt 글자가 되고, 모델이 쓴 `<tool_call>` 글자가 parser를
  지나 tool_calls가 되는 길. token 수는 진짜 tokenizer로 잰 표에서 찾는다.
- 뒤쪽: 실행 전에 이름과 인자를 검사하는 문. 틀리면 함수를 부르지 않고 무엇이 틀렸는지 알려 준다.

step01에서 바뀐 파일:
- tools.py     Tool에 parameters(JSON Schema)를 더했다. execute가 이름과 인자를 먼저 검사한다
- tokens.py    TokenTable(미리 잰 token 수의 표)을 더했다. count가 tools도 받는다
- llm.py       Completion에 completion_tokens를 더했다
- scenarios.py 주문 tool에 인자 schema를 붙였다
새 파일:
- schema.py    JSON Schema 일부(type, required, enum, additionalProperties)로 인자를 검사한다
- hermes.py    Qwen3 chat template(render_qwen3)과 vLLM hermes parser(parse_hermes)
- served.py    template → 생성 글자 → parser를 거치는 ServedLLM
- weather.py   글의 서울·도쿄 기온 예제
- labels.py    글의 헤드라인 분류 예제와 늘 깨지는 tool

짝이 되는 글: 「Tool Calling은 모델 안에서 어떤 글자로 오갈까?」,
「ReAct에서 도구가 예외를 던지면 그 예외는 어디로 갈까?」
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
