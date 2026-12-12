"""글 「ReAct: 생각 사이에 검색을 끼우면 무엇이 달라질까?」의 글자 ReAct loop 숫자를 지킨다."""

from mini_agent.react_text import (
    ACTION_RE,
    REACT_MAX_STEPS,
    run_hotpot_example,
    run_react_text,
    scripted,
)


def test_hotpot_example_prompt_grows_each_call():
    run = run_hotpot_example()
    # 글: 호출마다 보낸 prompt는 81자, 346자, 602자이고 마지막 prompt는 777자다.
    assert run.prompt_chars == [81, 346, 602]
    assert len(run.prompt) == 777


def test_hotpot_example_answers_after_two_searches():
    run = run_hotpot_example()
    # 글: 모델 호출 3번, search 실행 2번, 답은 Arthur's Magazine.
    assert len(run.prompt_chars) == 3
    assert run.searches == 2
    assert run.answer == "Arthur's Magazine"


def test_action_regex_reads_name_and_argument():
    m = ACTION_RE.search("Action 2: Search[First for Women]")
    # Action 줄에서 tool 이름과 인자를 뽑는다.
    assert m is not None and m.groups() == ("Search", "First for Women")


def test_max_steps_limits_unfinished_runs():
    never_finish = scripted(["Thought: hmm\nAction 1: Search[x]"] * 10)
    run = run_react_text(never_finish, {"Search": lambda q: "nothing"}, "q")
    # 논문이 HotpotQA에서 둔 최대 7 step에서 답 없이 멈춘다.
    assert REACT_MAX_STEPS == 7
    assert run.answer is None and len(run.prompt_chars) == 7


def test_unreadable_action_is_reported_as_observation():
    run = run_react_text(scripted(["no action here", "Action 2: Finish[ok]"]), {}, "q")
    # 읽을 수 없는 Action은 loop를 멈추지 않고 Observation으로 알려 준다.
    assert "Observation 1: Invalid action." in run.prompt
    assert run.answer == "ok"
