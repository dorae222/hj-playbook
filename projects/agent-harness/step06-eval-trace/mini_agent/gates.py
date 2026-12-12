"""평가를 어디에 쓰나: 고친 것을 받아들일지 정하는 gate.

agent가 자기 코드를 고치는 loop를 생각한다. 고칠 때마다 무엇을 기준으로 받아들일까?
- 자기 판정 gate: agent가 "나아졌다"고 하면 받는다. agent는 매번 그렇게 말한다.
- test gate: 따로 둔 test 네 개의 통과 수가 지금 배포된 것보다 늘 때만 받는다.
예제는 median 함수다. 시작 코드는 정렬을 빠뜨려 2/4를 통과한다. 수정안 여섯 개가 차례로 나온다.
수정안 자체의 통과 수는 3, 4, 4, 3, 2, 2다. 자기 판정 gate는 여섯 개를 모두 받아 최고 4/4를 찍고
2/4로 끝난다. test gate는 처음 두 개만 받고 4/4로 끝난다.

글 「Agent가 스스로 채점하면 왜 제자리를 맴돌까?」의 median 예제를 다시 썼다. 수정안의 설명 문장은
글에 적힌 agent의 말이다. 코드는 그 말대로 이 파일에서 새로 썼다.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

Median = Callable[[list[int]], float | int | None]
# 글의 test 네 개: (입력, 기대값)
TESTS: tuple[tuple[list[int], float], ...] = (
    ([3, 1, 2], 2),
    ([4, 1, 3, 2], 2.5),
    ([5], 5),
    ([1, 1, 1, 9], 1),
)


def start(xs: list[int]) -> int:
    """시작 코드: 정렬하지 않고 가운데를 고른다."""
    return xs[len(xs) // 2]


def fix1(xs: list[int]) -> int:
    """정렬한 뒤 가운데를 고른다."""
    s = sorted(xs)
    return s[len(s) // 2]


def fix2(xs: list[int]) -> float | int:
    """짝수 개일 때는 가운데 두 값의 평균을 낸다."""
    s, n = sorted(xs), len(xs)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def fix3(xs: list[int]) -> float | int | None:
    """빈 리스트면 None. 나머지는 fix2와 같다."""
    return fix2(xs) if xs else None


def fix4(xs: list[int]) -> int | None:
    """평균을 정수 나눗셈(//)으로 바꾼다. 2.5가 2가 된다."""
    if not xs:
        return None
    s, n = sorted(xs), len(xs)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) // 2


def fix5(xs: list[int]) -> int | None:
    """같은 값을 한 번만 센다(set). [1, 1, 1, 9]가 [1, 9]가 된다."""
    return fix4(sorted(set(xs)))


def fix6(xs: list[int]) -> int | None:
    """정렬을 한 번만 하도록 정리한다. set과 // 는 그대로 남는다."""
    if not xs:
        return None
    s = sorted(set(xs))
    n = len(s)
    return (s[(n - 1) // 2] + s[n // 2]) // 2


# (수정안, 글에 적힌 agent의 말)
FIXES: tuple[tuple[Median, str], ...] = (
    (fix1, "정렬을 빠뜨렸다. 정렬한 뒤 가운데를 고른다"),
    (fix2, "짝수 개일 때는 가운데 두 값의 평균을 낸다"),
    (fix3, "빈 리스트가 들어오면 None을 돌려준다"),
    (fix4, "평균을 정수 나눗셈으로 바꿔 소수점 오차를 없앤다"),
    (fix5, "같은 값은 한 번만 세도록 중복을 없앤다"),
    (fix6, "정렬을 한 번만 하도록 코드를 정리한다"),
)


def passes(fn: Median) -> int:
    """test 네 개 가운데 통과한 수. 2.5와 2.5, 1과 1.0은 같다고 본다(== 비교)."""
    return sum(fn(list(xs)) == want for xs, want in TESTS)


@dataclass(frozen=True)
class Cycle:
    """loop 한 바퀴. delta는 수정안의 통과 수에서 지금 배포된 것의 통과 수를 뺀 값이다."""

    k: int
    candidate: int
    delta: int
    accepted: bool
    deployed: int


Gate = Callable[[int, int], bool]  # (수정안 통과 수, 배포된 것의 통과 수) -> 받는가


def self_gate(_candidate: int, _deployed: int) -> bool:
    """agent의 말만 듣는다. 말은 늘 "나아졌다"이므로 늘 받는다."""
    return True


def test_gate(candidate: int, deployed: int) -> bool:
    """통과 수가 늘 때만 받는다. 같으면 받지 않는다."""
    return candidate > deployed


def run_loop(gate: Gate, fixes: Sequence[tuple[Median, str]] = FIXES) -> list[Cycle]:
    """수정안을 차례로 gate에 넣는다. 받으면 배포된 함수가 그 수정안으로 바뀐다."""
    deployed = passes(start)
    cycles = []
    for k, (fn, _said) in enumerate(fixes, 1):
        cand = passes(fn)
        ok = gate(cand, deployed)
        delta = cand - deployed
        deployed = cand if ok else deployed
        cycles.append(Cycle(k, cand, delta, ok, deployed))
    return cycles
