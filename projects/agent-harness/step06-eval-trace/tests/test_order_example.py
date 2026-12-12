"""글 「Workflow와 Agent는 무엇이 다를까?」의 주문 1042번 예제 숫자를 지킨다.

token 수는 글이 정한 가정 값(system+tools 400, user 30, tool 호출 25, 조회 결과 120,
환불 결과 60, 실패 결과 40)으로 센다.
"""

import pytest

from mini_agent.scenarios import (
    QUERY_A,
    QUERY_B,
    REFUND_ID,
    STEP_SUCCESS,
    all_steps_correct,
    run_agent_query,
    run_long_task,
    run_workflow_query,
)


def test_workflow_calls_model_twice_and_never_refunds():
    run = run_workflow_query(QUERY_A)
    # 글: workflow는 분류 130, 답 작성 250, 합 380.
    assert run.prompt_tokens == [130, 250]
    assert run.total_prompt_tokens == 380
    # 글: 사용자가 환불을 바라도 workflow에는 환불 단계가 없다.
    assert run.tools_called() == ["get_order"]


def test_agent_refunds_late_order_in_three_calls():
    run = run_agent_query(QUERY_A)
    # 글: agent는 430 → 575 → 660, 합 1665.
    assert run.prompt_tokens == [430, 575, 660]
    assert run.total_prompt_tokens == 1665
    assert run.tools_called() == ["get_order", "refund"]
    # 답에 환불 접수 번호가 들어간다.
    assert run.answer is not None and REFUND_ID in run.answer


def test_agent_without_refund_request_stops_after_lookup():
    run = run_agent_query(QUERY_B)
    # 글: 문의 B는 430 → 575, 합 1005. 환불하지 않는다.
    assert run.prompt_tokens == [430, 575]
    assert run.total_prompt_tokens == 1005
    assert "refund" not in run.tools_called()


def test_cost_ratios_match_post():
    workflow = run_workflow_query(QUERY_A).total_prompt_tokens
    # 글: agent는 workflow의 4.4배(문의 A), 2.6배(문의 B)를 읽는다.
    assert round(run_agent_query(QUERY_A).total_prompt_tokens / workflow, 1) == 4.4
    assert round(run_agent_query(QUERY_B).total_prompt_tokens / workflow, 1) == 2.6


def test_timeout_stops_at_max_turns():
    run = run_agent_query(QUERY_A, timeout=True, max_turns=5)
    # 글: get_order가 계속 timeout이면 호출 5번(430, 495, 560, 625, 690), 합 2800에서 멈춘다.
    assert run.prompt_tokens == [430, 495, 560, 625, 690]
    assert run.total_prompt_tokens == 2800
    assert run.answer is None
    assert run.stopped == "max_turns=5"
    # tool도 다섯 번 돌았고 모두 실패했다.
    assert [r.result.is_error for r in run.tool_runs] == [True] * 5


@pytest.mark.parametrize(
    ("k", "calls", "last", "total"),
    [(2, 3, 720, 1725), (5, 6, 1155, 4755), (10, 11, 1880, 12705), (20, 21, 3330, 39480)],
)
def test_long_task_cost_grows_quadratically(k, calls, last, total):
    run = run_long_task(k)
    # 글의 표: tool을 k번 부르면 모델은 k+1번, 마지막 호출 입력과 합은 표의 값.
    assert len(run.calls) == calls
    assert run.prompt_tokens[-1] == last
    assert run.total_prompt_tokens == total


def test_last_call_is_7_7_times_first_at_k20():
    run = run_long_task(20)
    # 글: k=20이면 마지막 호출이 첫 호출(430)의 7.7배를 읽는다.
    assert round(run.prompt_tokens[-1] / run.prompt_tokens[0], 1) == 7.7


def test_errors_compound_over_steps():
    # 글: 단계마다 0.95로 맞으면 10단계는 0.599, 20단계는 0.358만 모두 맞는다.
    assert round(all_steps_correct(STEP_SUCCESS, 10), 3) == 0.599
    assert round(all_steps_correct(STEP_SUCCESS, 20), 3) == 0.358
