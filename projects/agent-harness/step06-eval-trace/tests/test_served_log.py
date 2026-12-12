"""GPU에서 실제 모델로 남긴 trace(logs/served_trials.jsonl)를 GPU 없이 다시 채점한다."""

from __future__ import annotations

from collections import Counter

import pytest

from mini_agent.passk import mean_pass_hat_k
from mini_agent.served_eval import LOG_PATH, SERVED_TRIALS, TASKS, score_log, served_pass_k
from mini_agent.trace import CHAT, INPUT_TOKENS, read_jsonl, runs_of, tool_uses
from mini_agent.weather_eval import case_traces

pytestmark = pytest.mark.skipif(not LOG_PATH.exists(), reason="GPU 기록이 아직 없다")

# logs/README.md에 적은 그때의 출력: 과제별 성공 횟수
RECORDED_SUCCESSES = {"t1": 8, "t2": 0, "t3": 0, "t4": 0}


@pytest.fixture(scope="module")
def runs():
    """run_id → 그 실행의 trace."""
    return runs_of(read_jsonl(LOG_PATH))


def test_log_shape(runs):
    # 과제 4개 x trial 8번 = 실행 32번. 실행마다 run_id가 "t1#3" 꼴이다.
    assert len(runs) == len(TASKS) * SERVED_TRIALS == 32
    assert {rid.split("#")[0] for rid in runs} == {t.task_id for t in TASKS}


def test_rescoring_matches_recorded_output():
    # GPU에서 찍힌 성공 횟수와 pass^k를 파일만 읽어 다시 낸다. 둘이 다르면 채점 코드가 바뀐 것이다.
    scores = score_log(LOG_PATH)
    assert {tid: sum(s.success for s in v) for tid, v in scores.items()} == RECORDED_SUCCESSES
    for k in (1, 2, 4, 8):
        assert served_pass_k(scores, k) == 0.25
    # 성공이 과제마다 전부 아니면 전무라서, 글의 agent B처럼 k가 커져도 떨어지지 않는다.
    assert served_pass_k(scores, 8) == mean_pass_hat_k((8, 0, 0, 0), 8, 8)


def test_failure_patterns(runs):
    # 실패의 꼴: 한국어 도시 이름(t2), 비교할 도시 하나만(t3), 위치만 묻고 날씨는 안 부름(t4).
    patterns = {}
    for rid, events in runs.items():
        key = " ".join(u.short() for u in tool_uses(events))
        patterns.setdefault(rid.split("#")[0], Counter())[key] += 1
    assert patterns["t2"]["get_weather(city=부산)"] == 6
    assert patterns["t3"] == Counter({"get_weather(city=Seoul)": 8})
    assert patterns["t4"] == Counter({"get_location()": 8})


def test_server_token_count_matches_our_table(runs):
    # vLLM이 센 서울 질문의 첫 호출 입력(263)이 우리가 Qwen3 template으로 잰 값과 같다.
    ours = next(e for e in case_traces()["C 앞에 get_location 한 번 더"] if e.operation == CHAT)
    served = {
        events[0].attrs[INPUT_TOKENS] for rid, events in runs.items() if rid.startswith("t1#")
    }
    assert served == {ours.attrs[INPUT_TOKENS]} == {263}
