"""ARES 글의 숫자: 두 시스템의 세 축 점수와 단어 겹침 judge의 성적."""

from __future__ import annotations

import ares_toy as ares
import pytest


@pytest.mark.parametrize(
    ("system", "want"),
    [
        # 글의 출력: 검색이 약한 시스템 CR 4/6, AF 6/6, AR 4/6
        ("weak retrieval", (4, 6, 4)),
        # 글의 출력: 생성이 약한 시스템 CR 6/6, AF 4/6, AR 4/6
        ("weak generation", (6, 4, 4)),
    ],
)
def test_three_axes(system: str, want: tuple[int, int, int]) -> None:
    s = ares.system_scores(system)
    got = (s["context_relevance"], s["answer_faithfulness"], s["answer_relevance"])
    assert got == want


def test_failed_questions() -> None:
    # 글의 출력: t1, t3은 CR 0 AF 1 AR 0, t4, t5는 CR 1 AF 0 AR 0
    def wrong(system: str) -> dict:
        labs = ares.system_labels(system)
        return {q: (x.cr, x.af, x.ar) for q, x in labs.items() if (x.cr, x.af, x.ar) != (1, 1, 1)}

    assert wrong("weak retrieval") == {"t1": (0, 1, 0), "t3": (0, 1, 0)}
    assert wrong("weak generation") == {"t4": (1, 0, 0), "t5": (1, 0, 0)}


def test_pair_counts() -> None:
    # 글: 정답 짝 6개, weak negative 21개, strong negative 9개(짝 36개)
    pairs = ares.judge_pairs()
    assert {k: len(v) for k, v in pairs.items()} == {"positive": 6, "weak": 21, "strong": 9}
    # 글: 같은 기사의 다른 chunk가 없는 t4는 t6을 strong negative로 쓴다
    assert ares.strong_fallback("t4") == "t6"


def test_overlap_judge() -> None:
    # 글의 출력: 정답 6/6, weak 20/21, strong 2/9 맞힘
    acc = ares.judge_accuracy(ares.judge_pairs())
    assert acc == {"positive": (6, 6), "weak": (20, 21), "strong": (2, 9)}


def test_weak_scores() -> None:
    # 글의 그림: weak negative는 한 점(0.316)을 빼면 모두 0
    weak = sorted(p.score for p in ares.judge_pairs()["weak"])
    assert round(weak[-1], 3) == 0.316
    assert weak[-2] == 0.0


def test_unseparable_t3() -> None:
    # 글의 출력: t3 정답 chunk cosine 0.396 <= strong negative t2 0.408. 이런 짝은 이것 하나다
    bad = ares.unseparable(ares.judge_pairs())
    assert [(p.query, n.chunk) for p, n in bad] == [("t3", "t2")]
    pos, neg = bad[0]
    assert (round(pos.score, 3), round(neg.score, 3)) == (0.396, 0.408)


def test_stopwords() -> None:
    # 글의 예제가 쓴 불용어 23개
    assert len(ares.STOP) == 23
    assert ares.bow("What did the Port Union press") == {
        "did": 1,
        "port": 1,
        "union": 1,
        "press": 1,
    }
