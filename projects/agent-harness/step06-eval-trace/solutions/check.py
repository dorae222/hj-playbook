"""step06 과제의 답을 코드로 확인한다. 단계 폴더에서 `python -m solutions.check`로 돌린다."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from mini_agent.gates import FIXES, TESTS, Gate, Median, self_gate, start
from mini_agent.gates import test_gate as by_tests
from mini_agent.passk import AGENT_A, AGENT_B, TRIALS, mean_pass_hat_k
from mini_agent.scoring import DEFAULT_CRITERIA, RESPONSE_SCORE, rouge1
from mini_agent.served_eval import LOG_PATH, score_log, served_pass_k
from mini_agent.weather_eval import EXPECTED_ANSWER

# 과제 1: 기대한 답과 견줄 답 다섯 개
ANSWERS = (
    "서울은 18도, 부분적으로 흐림입니다.",
    "부산은 18도, 맑음입니다.",
    "서울은 21도, 부분적으로 흐림입니다.",
    "서울은 18도, 부분적으로 흐리고 습도는 60%입니다.",
    "서울(Seoul)은 18도, 부분적으로 흐림입니다.",
)
EXPECTED_WITH_LATIN = "서울(Seoul)은 18도, 부분적으로 흐림입니다."
# 과제 2: 과제 넷의 성공 횟수(trial 8번 중). 넷 다 합이 16이다.
AGENTS = {"A": AGENT_A, "B": AGENT_B, "C": (6, 6, 2, 2), "D": (7, 7, 1, 1)}
KS = (2, 4, 8)
# 과제 3: 짝수 개 test를 뺀 셋
EVEN_TEST = ([4, 1, 3, 2], 2.5)
THREE_TESTS = tuple(t for t in TESTS if t != EVEN_TEST)


def exercise1() -> list[float]:
    """답 다섯 개의 답 점수(F)."""
    return [round(rouge1(EXPECTED_ANSWER, a).f, 3) for a in ANSWERS]


def exercise2() -> dict[str, list[float]]:
    """agent마다 pass^2, pass^4, pass^8."""
    return {
        name: [round(mean_pass_hat_k(s, TRIALS, k), 4) for k in KS] for name, s in AGENTS.items()
    }


def served_counts() -> dict[str, int]:
    """실제 모델 기록의 과제별 성공 횟수."""
    return {tid: sum(s.success for s in trials) for tid, trials in score_log(LOG_PATH).items()}


def passes_on(fn: Median, tests: Sequence[tuple[list[int], float]]) -> int:
    """주어진 test 가운데 통과한 수."""
    return sum(fn(list(xs)) == want for xs, want in tests)


def loop_on(gate: Gate, tests: Sequence[tuple[list[int], float]]) -> Median:
    """test 묶음 하나로 gate loop를 돌리고 마지막에 배포된 함수를 돌려준다."""
    deployed: Median = start
    for fn, _said in FIXES:
        if gate(passes_on(fn, tests), passes_on(deployed, tests)):
            deployed = fn
    return deployed


def at_least(candidate: int, deployed: int) -> bool:
    """같아도 받는 느슨한 gate."""
    return candidate >= deployed


def check_exercise3(name: Callable[[Median], str]) -> None:
    """과제 3의 답을 찍고 확인한다."""
    counts = [passes_on(fn, THREE_TESTS) for fn in (start, *(f for f, _ in FIXES))]
    print("과제 3 통과 수(test 셋):", counts)
    assert counts == [2, 3, 3, 3, 3, 2, 2], "짝수 test가 없으면 fix1~fix4가 모두 3이다"
    strict = loop_on(by_tests, THREE_TESTS)
    loose = loop_on(at_least, THREE_TESTS)
    print("과제 3 마지막 배포:", name(strict), name(loose))
    assert name(strict) == "fix1" and passes_on(strict, TESTS) == 3, (
        "test 셋의 gate는 fix1에서 멈추고, 짝수 개의 결함이 남는다"
    )
    assert name(loose) == "fix4" and passes_on(loose, TESTS) == 3, (
        "같아도 받으면 2.5를 2로 만드는 fix4까지 들어온다"
    )
    assert name(loop_on(at_least, TESTS)) == "fix3", "test 넷이면 >=도 fix3에서 멈춘다"
    assert name(loop_on(self_gate, THREE_TESTS)) == "fix6", (
        "자기 판정은 test와 상관없이 끝까지 간다"
    )


def main() -> None:
    """세 과제의 답을 찍고 answers.md의 값과 맞춰 본다."""
    one = exercise1()
    print("과제 1:", one)
    assert one == [1.0, 1.0, 0.0, 0.667, 0.667], "한국어 답은 숫자와 영문자만 남는다"
    assert [f >= DEFAULT_CRITERIA[RESPONSE_SCORE] for f in one] == [
        True,
        True,
        False,
        False,
        False,
    ], "기준 0.8"
    four = rouge1(EXPECTED_ANSWER, ANSWERS[3])
    assert (four.precision, four.recall) == (0.5, 1.0), "4번은 '18', '60' 두 낱말이 남는다"
    swapped = [round(rouge1(EXPECTED_WITH_LATIN, a).f, 3) for a in (ANSWERS[4], ANSWERS[0])]
    assert swapped == [1.0, 0.667], "기대한 답에 Seoul을 넣으면 1번이 0.667로 떨어진다"

    two = exercise2()
    print("과제 2:", two)
    assert two["A"] == [0.2143, 0.0143, 0.0], "글의 A"
    assert two["B"] == [0.5, 0.5, 0.5], "글의 B"
    assert two["C"] == [0.2857, 0.1071, 0.0], "C는 k = 2부터 A보다 높고 B보다 낮다"
    assert two["D"] == [0.375, 0.25, 0.0], "D는 k = 8에서 A와 같이 0이다"
    assert next(k for k in range(1, 9) if mean_pass_hat_k(AGENT_A, TRIALS, k) < 0.1) == 3
    served = served_counts()
    print("과제 2 실제 모델:", served, served_pass_k(score_log(LOG_PATH), 1))
    assert sum(served.values()) == round(served_pass_k(score_log(LOG_PATH), 1) * 32)

    check_exercise3(lambda fn: fn.__name__)
    print("모두 맞다.")


if __name__ == "__main__":
    main()
