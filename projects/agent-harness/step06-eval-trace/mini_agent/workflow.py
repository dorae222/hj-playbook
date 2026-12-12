"""순서를 코드가 정하는 workflow: 분류 → 조회 → 답 작성.

agent와 견주려고 둔다. 모델은 두 번만 부른다. 한 번은 문의를 분류하고 주문 번호를 뽑는 데,
한 번은 조회 결과로 답을 쓰는 데. 조회는 모델이 정하지 않고 코드가 늘 한 번 한다.
그래서 비용과 호출 수가 미리 정해진다. 대신 코드에 없는 길(환불)은 사용자가 바라도 가지 않는다.

실제: Anthropic 「Building effective agents」의 prompt chaining과 같은 꼴이다.
https://www.anthropic.com/engineering/building-effective-agents
줄인 것: 분류 결과에 따라 다른 길로 가는 routing은 없다. 길은 하나다.
"""

from __future__ import annotations

import json

from mini_agent.llm import LLM
from mini_agent.loop import LLMCall, RunResult, ToolRun
from mini_agent.messages import Message, ToolCall, system, user
from mini_agent.tools import Tool, execute


def run_fixed_workflow(
    llm: LLM,
    lookup: Tool,
    question: str,
    classify_prompt: str,
    answer_prompt: str,
) -> RunResult:
    """분류 → lookup → 답 작성의 세 단계를 늘 같은 순서로 돈다.

    Args:
        llm: 분류와 답 작성에 쓸 모델.
        lookup: 코드가 부를 조회 tool. 분류 결과의 order_id를 인자로 받는다.
        question: 사용자 문의.
        classify_prompt: 분류 호출의 system 글자. 모델은 {"order_id": …} JSON을 낸다.
        answer_prompt: 답 작성 호출의 system 글자.
    """
    result = RunResult(answer=None, stopped=None, messages=[])

    # 1단계: 분류. tool 목록을 주지 않는다. 모델은 JSON 글자만 낸다.
    classify_in = [system(classify_prompt), user(question)]
    first = llm.complete(classify_in, [])
    result.calls.append(LLMCall(1, first.prompt_tokens, first.message))
    order_id = json.loads(first.message.content)["order_id"]

    # 2단계: 조회. 모델이 아니라 코드가 부른다.
    call = ToolCall("w-1", lookup.name, {"order_id": order_id})
    looked_up: Message = execute(call, [lookup])
    result.tool_runs.append(ToolRun(1, call, looked_up))

    # 3단계: 답 작성. 조회 결과를 붙여 한 번 더 부른다.
    answer_in = [system(answer_prompt), user(question), looked_up]
    second = llm.complete(answer_in, [])
    result.calls.append(LLMCall(2, second.prompt_tokens, second.message))
    result.messages = [*answer_in, second.message]
    result.answer = second.message.content
    return result
