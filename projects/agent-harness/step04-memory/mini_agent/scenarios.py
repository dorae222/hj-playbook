"""글 「Workflow와 Agent는 무엇이 다를까?」의 주문 문의 예제.

쇼핑몰 고객이 "주문 1042번이 아직 안 왔어요. 늦었으면 환불해 주세요."라고 묻는다.
- workflow: 분류 → 조회 → 답 작성. 모델 2번, 입력 token 합 380. 환불은 하지 않는다.
- agent: 조회 → 환불 → 답. 모델 3번, 입력 token 합 1665. 환불을 한다.
token 수는 글이 정한 가정 값이다(실측이 아니다). 아래 TOK_* 상수가 그 값이다.

모델은 FakeLLM이고, 응답 표(agent_rules)가 메시지 목록을 읽고 다음 행동을 정한다.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from mini_agent.llm import FakeLLM, Rule, last, tool_results
from mini_agent.loop import DEFAULT_MAX_TURNS, RunResult, run_agent
from mini_agent.messages import Message, system, user
from mini_agent.tokens import AssumedCost
from mini_agent.tools import Tool
from mini_agent.workflow import run_fixed_workflow

# ---- 글의 token 가정 값(출처: 글의 표 "token 가정") ----
TOK_SYSTEM_TOOLS = 400  # agent의 system 글자 + tool 두 개의 설명
TOK_CLASSIFY_PROMPT = 100  # workflow 분류 호출의 지시
TOK_ANSWER_PROMPT = 100  # workflow 답 작성 호출의 지시
TOK_USER = 30  # 사용자 문의 한 줄
TOK_TOOL_CALL = 25  # tool을 부르는 assistant 메시지 하나
TOK_ORDER_RESULT = 120  # get_order 결과
TOK_REFUND_RESULT = 60  # refund 결과
TOK_ERROR_RESULT = 40  # 실패한 tool 결과 하나

# ---- 예제의 주문 ----
ORDER_ID = 1042
ORDERS = {ORDER_ID: {"status": "배송 중", "late_days": 5}}
REFUND_ID = "R-77"
# step02에서 더한 인자 schema. 두 tool 모두 정수 주문 번호 하나만 받는다.
ORDER_ID_SCHEMA = {
    "type": "object",
    "properties": {"order_id": {"type": "integer"}},
    "required": ["order_id"],
    "additionalProperties": False,
}

QUERY_A = "주문 1042번이 아직 안 왔어요. 늦었으면 환불해 주세요."
QUERY_B = "주문 1042번이 아직 안 왔어요."

AGENT_SYSTEM = (
    "너는 쇼핑몰 고객 문의를 돕는다. get_order로 주문을 조회하고, "
    "늦은 주문은 고객이 바라면 refund로 환불한다."
)
CLASSIFY_PROMPT = '문의에서 주문 번호를 뽑아 {"order_id": 번호} JSON으로만 답하라.'
ANSWER_PROMPT = "조회 결과를 보고 배송 상황을 짧게 안내하라."

# 긴 작업 예제: tool 결과 하나가 get_order 결과만큼 길다고 둔다.
TOK_LOOKUP_RESULT = TOK_ORDER_RESULT
LONG_TASK_KS = (2, 5, 10, 20)

# 단계마다 맞을 확률(글의 가정)
STEP_SUCCESS = 0.95


def assumed_cost() -> AssumedCost:
    """글의 token 가정 값을 담은 counter."""
    return AssumedCost(
        system={
            AGENT_SYSTEM: TOK_SYSTEM_TOOLS,
            CLASSIFY_PROMPT: TOK_CLASSIFY_PROMPT,
            ANSWER_PROMPT: TOK_ANSWER_PROMPT,
        },
        user=TOK_USER,
        tool_call=TOK_TOOL_CALL,
        tool_result={
            "get_order": TOK_ORDER_RESULT,
            "refund": TOK_REFUND_RESULT,
            "lookup": TOK_LOOKUP_RESULT,
        },
        error_result=TOK_ERROR_RESULT,
    )


# ---- tool ----


def get_order(order_id: int) -> str:
    """주문 상태를 JSON 글자로."""
    return json.dumps({"order_id": order_id, **ORDERS[order_id]}, ensure_ascii=False)


def get_order_timeout(order_id: int) -> str:
    """주문 서버가 응답하지 않는 경우. 늘 TimeoutError를 던진다."""
    raise TimeoutError(f"order service did not answer for {order_id}")


def refund(order_id: int) -> str:
    """환불을 접수하고 접수 번호를 돌려준다."""
    return json.dumps({"order_id": order_id, "refund_id": REFUND_ID})


def order_tools(timeout: bool = False) -> list[Tool]:
    """get_order와 refund. timeout=True면 get_order가 늘 실패한다."""
    lookup = get_order_timeout if timeout else get_order
    return [
        Tool(
            "get_order", "주문 번호로 배송 상태와 늦은 날 수를 조회한다.", lookup, ORDER_ID_SCHEMA
        ),
        Tool("refund", "주문을 환불하고 접수 번호를 돌려준다.", refund, ORDER_ID_SCHEMA),
    ]


# ---- 응답 표 ----


def _order_id(messages: Sequence[Message]) -> int:
    """첫 user 메시지에서 주문 번호를 뽑는다."""
    question = next(m.content for m in messages if m.role == "user")
    match = re.search(r"\d+", question)
    if match is None:
        raise ValueError(f"문의에 주문 번호가 없다: {question}")
    return int(match.group())


def _wants_refund(messages: Sequence[Message]) -> bool:
    return any(m.role == "user" and "환불" in m.content for m in messages)


def _is_late_and_not_refunded(messages: Sequence[Message]) -> bool:
    m = last(messages)
    if m.role != "tool" or m.name != "get_order" or m.is_error:
        return False
    late = json.loads(m.content)["late_days"] > 0
    return late and _wants_refund(messages) and not tool_results(messages, "refund")


def _answer(messages: Sequence[Message]) -> tuple[str, list]:
    order = json.loads(tool_results(messages, "get_order")[-1].content)
    text = f"주문 {order['order_id']}번은 {order['status']}이고 {order['late_days']}일 늦었습니다."
    refunds = tool_results(messages, "refund")
    if refunds:
        text += f" 환불을 접수했습니다({json.loads(refunds[-1].content)['refund_id']})."
    return text, []


def agent_rules() -> list[Rule]:
    """주문 문의 agent의 응답 표. 위에서부터 맞는 첫 줄을 쓴다."""
    return [
        Rule(
            "문의를 받으면 주문부터 조회",
            lambda ms: last(ms).role == "user",
            lambda ms: ("", [("get_order", {"order_id": _order_id(ms)})]),
        ),
        Rule(
            "조회가 실패하면 다시 조회",
            lambda ms: last(ms).name == "get_order" and last(ms).is_error,
            lambda ms: ("", [("get_order", {"order_id": _order_id(ms)})]),
        ),
        Rule(
            "늦었고 환불을 바라면 환불",
            _is_late_and_not_refunded,
            lambda ms: ("", [("refund", {"order_id": _order_id(ms)})]),
        ),
        Rule("그 밖에는 답", lambda ms: True, _answer),
    ]


def workflow_rules() -> list[Rule]:
    """workflow의 두 호출(분류, 답 작성)에 답하는 응답 표."""
    return [
        Rule(
            "분류",
            lambda ms: ms[0].content == CLASSIFY_PROMPT,
            lambda ms: (json.dumps({"order_id": _order_id(ms)}), []),
        ),
        Rule("답 작성", lambda ms: ms[0].content == ANSWER_PROMPT, _answer),
    ]


# ---- 실행 ----


def run_agent_query(
    query: str = QUERY_A, timeout: bool = False, max_turns: int = DEFAULT_MAX_TURNS
) -> RunResult:
    """주문 문의 하나를 agent로 돌린다."""
    llm = FakeLLM(agent_rules(), assumed_cost())
    start = [system(AGENT_SYSTEM), user(query)]
    return run_agent(llm, order_tools(timeout), start, max_turns=max_turns)


def run_workflow_query(query: str = QUERY_A) -> RunResult:
    """주문 문의 하나를 workflow로 돌린다."""
    llm = FakeLLM(workflow_rules(), assumed_cost())
    lookup = order_tools()[0]
    return run_fixed_workflow(llm, lookup, query, CLASSIFY_PROMPT, ANSWER_PROMPT)


def run_long_task(k: int) -> RunResult:
    """tool을 k번 차례로 부른 뒤 답하는 긴 작업. 모델은 k+1번 불린다."""
    rules = [
        Rule(
            "아직 덜 찾았으면 다음 자료",
            lambda ms: len(tool_results(ms)) < k,
            lambda ms: ("", [("lookup", {"step": len(tool_results(ms)) + 1})]),
        ),
        Rule("다 찾았으면 답", lambda ms: True, lambda ms: (f"자료 {k}개를 정리했습니다.", [])),
    ]
    llm = FakeLLM(rules, assumed_cost())
    tools = [Tool("lookup", "자료 하나를 찾는다.", lambda step: f"자료 {step}")]
    start = [system(AGENT_SYSTEM), user(f"자료 {k}개를 차례로 찾아 정리해 줘.")]
    return run_agent(llm, tools, start, max_turns=k + 1)


def all_steps_correct(p: float, n: int) -> float:
    """단계마다 맞을 확률이 p일 때 n단계가 모두 맞을 확률. 단계끼리 독립이라고 둔다."""
    return p**n
