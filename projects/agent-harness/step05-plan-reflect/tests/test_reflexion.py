"""Reflexion의 trial, reflection, memory 비교.

숫자는 「Agent는 실패한 시도에서 무엇을 남길까? (Reflexion)」과 같다. token은 o200k_base 표에서 찾는다.
"""

from __future__ import annotations

from mini_agent.reflexion import (
    ANSWER_KEY,
    MEMORY_VARIANTS,
    REFLECTION,
    TRIAL1,
    TRIAL2,
    actor_head,
    compare_memory,
    evaluator,
    format_reflections,
    mart_actor,
    reflect_prompt,
    run_reflexion,
    run_trial,
)
from mini_agent.textloop import o200k

COUNT = o200k()


def test_evaluator_is_exact_match() -> None:
    assert evaluator(ANSWER_KEY) and evaluator(" 8600원 "), "앞뒤 빈칸만 무시한다"
    assert not evaluator("3600원"), "trial 1의 답"
    assert not evaluator("8,600원") and not evaluator("8600"), "꼴이 다르면 틀림(exact match)"
    assert not evaluator(None), "답 없이 끝난 trial"


def test_trial1_fails() -> None:
    run = run_trial("", COUNT)
    assert run.answer == "3600원", "품절을 보고 사과 값만 답한다"
    assert run.prompt_tokens == [290, 320, 347, 393], "trial 1 호출마다의 입력 token"
    assert sum(run.prompt_tokens) == 1350, "trial 1 입력 합"
    assert COUNT(actor_head()) == 290, "지시문·도구 설명·예시·질문"
    assert "Observation 2: 품절\n" in run.scratch, "마트 Price는 배에 품절을 돌려준다"


def test_reflection_call() -> None:
    scratch = run_trial("", COUNT).scratch
    assert COUNT(reflect_prompt(scratch)) == 206, "reflection 호출의 입력"
    assert COUNT(REFLECTION) == 57, "reflection 본문"
    assert COUNT(scratch) == 124, "trial 1의 Thought·Action·Observation"
    assert round(COUNT(scratch) / COUNT(REFLECTION), 2) == 2.18, "기록이 reflection보다 2.18배 길다"


def test_reflexion_loop() -> None:
    run = run_reflexion(COUNT)
    assert [t.answer for t in run.trials] == ["3600원", "8600원"], "trial 2에서 맞힌다"
    assert run.trials[1].prompt_tokens == [387, 417, 444, 484, 527], "trial 2 호출마다의 입력"
    assert sum(run.trials[1].prompt_tokens) == 2259, "trial 2 입력 합"
    assert run.memory == [REFLECTION], "memory에는 reflection 하나"
    assert run.calls == 4 + 1 + 5 == 10, "trial 1 네 번 + reflection 한 번 + trial 2 다섯 번"
    assert run.prompt_tokens == 1350 + 206 + 2259 == 3815, "입력 token 합"


def test_reflexion_stops_without_wasted_reflection() -> None:
    run = run_reflexion(COUNT, max_trials=1)
    assert len(run.trials) == 1 and run.reflections == [], (
        "다음 trial이 없으면 reflection을 쓰지 않는다"
    )


def test_actor_follows_memory() -> None:
    with_memory = actor_head(format_reflections([REFLECTION]))
    outputs = [mart_actor(with_memory + "Thought 1: \nThought 2: \n")]
    assert "Market[배]" in outputs[0], "reflection이 있으면 셋째 step에서 시장을 본다"
    assert len(TRIAL1) == 4 and len(TRIAL2) == 5, "trial 2는 Market 한 step이 더 있다"


def test_memory_variants() -> None:
    rows = {r.name: r for r in compare_memory(COUNT)}
    assert tuple(rows) == MEMORY_VARIANTS, "글의 표와 같은 순서"
    expected = {
        "없음": (0, 1774, 0),
        "Reflection 하나": (97, 2259, 485),
        "지난 trial 기록 전체": (169, 2619, 845),
        "기록 전체 + Reflection": (266, 3104, 1330),
    }
    for name, (mem, total, extra) in expected.items():
        row = rows[name]
        assert (row.memory_tokens, row.trial_tokens, row.extra) == (mem, total, extra), (
            f"{name}: 글의 표"
        )
    for row in rows.values():
        # memory는 trial 2의 다섯 호출에 모두 들어간다. 더 읽은 양 = memory token x 5.
        assert row.extra == row.memory_tokens * 5, f"{row.name}: memory를 호출마다 다시 읽는다"
