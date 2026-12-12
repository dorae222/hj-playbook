"""실제 모델로 과제 4개를 8번씩 돌려 trace를 남기고, trace만 읽어 pass^k를 낸다.

pass^k 글의 예제(과제 4개 x trial 8번)를 실제 모델로 한 번 해 본다. 과제는 날씨 agent의 질문 넷이다.
trial 하나의 성공은 τ-bench처럼 끝난 뒤의 결과로 센다.
1. tool 호출 목록이 기대와 맞는다(Match는 과제마다 정한다).
2. 답에 꼭 들어가야 할 글자(기온 숫자)가 모두 들어 있다.
돌리는 쪽(run_trials)은 GPU가 있는 곳에서 한 번 돌리고 trace를 logs/에 남긴다.
채점하는 쪽(score_log)은 그 파일만 읽으므로 GPU 없이 노트북과 테스트에서 다시 돈다.

실제: 성공 조건의 꼴은 τ-bench(arXiv:2406.12045)의 소매 과제 채점(database 결과와 답에 든 글자)을 따랐다.
과제, 기대한 호출, 꼭 들어갈 글자는 이 단계가 정했다.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from mini_agent.llm import LLM
from mini_agent.loop import run_agent
from mini_agent.messages import system, user
from mini_agent.passk import mean_pass_hat_k
from mini_agent.scoring import Match, trajectory_match
from mini_agent.trace import (
    ToolUse,
    TraceEvent,
    final_answer,
    read_jsonl,
    runs_of,
    tool_uses,
    trace_run,
    write_jsonl,
)
from mini_agent.weather_eval import SYSTEM, weather_tools

SERVED_TRIALS = 8  # pass^k 글의 예제와 같은 trial 수
LOG_PATH = Path(__file__).resolve().parents[1] / "logs" / "served_trials.jsonl"


@dataclass(frozen=True)
class Task:
    """과제 하나.

    Attributes:
        task_id: run_id 앞에 붙는 이름(t1~t4).
        question: 사용자의 말.
        expected: 기대한 tool 호출 (이름, 인자)의 목록.
        match: 목록을 견주는 방식.
        must_contain: 답에 꼭 들어가야 할 글자.
    """

    task_id: str
    question: str
    expected: tuple[tuple[str, dict], ...]
    match: Match
    must_contain: tuple[str, ...]


def _w(city: str) -> tuple[str, dict]:
    return ("get_weather", {"city": city})


TASKS: tuple[Task, ...] = (
    Task("t1", "서울 날씨 알려줘", (_w("Seoul"),), Match.EXACT, ("18",)),
    Task("t2", "부산 날씨 어때?", (_w("Busan"),), Match.EXACT, ("21",)),
    # 두 도시는 어느 쪽을 먼저 불러도 된다.
    Task(
        "t3",
        "서울과 대구 중 어디가 더 따뜻해?",
        (_w("Seoul"), _w("Daegu")),
        Match.ANY_ORDER,
        ("24",),
    ),
    Task(
        "t4",
        "지금 내가 있는 곳 날씨 알려줘",
        (("get_location", {}), _w("Seoul")),
        Match.EXACT,
        ("18",),
    ),
)


def run_trials(
    llm: LLM, tasks: Sequence[Task] = TASKS, trials: int = SERVED_TRIALS, out: Path = LOG_PATH
) -> int:
    """과제마다 trials번 돌려 trace를 out에 붙인다. run_id는 "t1#3"(과제 t1의 셋째 trial) 꼴이다."""
    written = 0
    for task in tasks:
        for i in range(1, trials + 1):
            run = run_agent(llm, weather_tools(), [system(SYSTEM), user(task.question)])
            written += write_jsonl(trace_run(run, f"{task.task_id}#{i}"), out)
    return written


@dataclass(frozen=True)
class TrialScore:
    """trial 하나의 채점. 두 조건을 따로 남겨 어디서 실패했는지 본다."""

    run_id: str
    tools_ok: bool
    answer_ok: bool

    @property
    def success(self) -> bool:
        """두 조건을 모두 만족했는지."""
        return self.tools_ok and self.answer_ok


def score_trial(task: Task, events: Sequence[TraceEvent]) -> TrialScore:
    """trace 하나를 과제의 기대와 견준다."""
    expected = [ToolUse(name, args) for name, args in task.expected]
    tools_ok = trajectory_match(expected, tool_uses(events), task.match)
    answer = final_answer(events)
    answer_ok = all(s in answer for s in task.must_contain)
    return TrialScore(events[0].run_id, tools_ok, answer_ok)


def score_log(path: Path = LOG_PATH, tasks: Sequence[Task] = TASKS) -> dict[str, list[TrialScore]]:
    """trace 파일을 읽어 과제마다 trial 채점 목록을 돌려준다."""
    by_id = {t.task_id: t for t in tasks}
    out: dict[str, list[TrialScore]] = {t.task_id: [] for t in tasks}
    for run_id, events in runs_of(read_jsonl(path)).items():
        task = by_id[run_id.split("#")[0]]
        out[task.task_id].append(score_trial(task, events))
    return out


def served_pass_k(scores: dict[str, list[TrialScore]], k: int) -> float:
    """과제마다 성공 횟수를 세어 pass^k 평균을 낸다. 과제마다 trial 수가 같아야 한다."""
    counts = [sum(s.success for s in trials) for trials in scores.values()]
    n = {len(trials) for trials in scores.values()}
    if len(n) != 1:
        raise ValueError(f"과제마다 trial 수가 다르다: {n}")
    return mean_pass_hat_k(counts, n.pop(), k)
