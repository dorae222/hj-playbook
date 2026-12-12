"""judge_scifact의 함수: 작은 가짜 데이터로 짝 만들기, 특징, 단어 겹침, PPI를 확인한다."""

from __future__ import annotations

import judge_scifact as js
import numpy as np
from scifact import Doc, Query

DOCS = [
    Doc("d1", "Title one", ("Aspirin lowers fever.", "It was cheap.", "Samples were small.")),
    Doc("d2", "Title two", ("Mice ran fast.", "Cells divided.")),
    Doc("d3", "Title three", ("Rain fell.",)),
]
QUERY = Query("q", "Aspirin reduces fever", frozenset({"d1"}), {"d1": ((0,),)})


def test_make_pairs() -> None:
    sents = js.Sentences.from_docs(DOCS)
    pairs = js.make_pairs([QUERY], DOCS, sents)
    kinds = [p.kind for p in pairs]
    # 근거 문장 하나 -> positive 1, strong 1, weak 2
    assert kinds.count("positive") == 1 and kinds.count("strong") == 1
    assert kinds.count("weak") == js.WEAK_PER_POSITIVE
    strong = next(p for p in pairs if p.kind == "strong")
    # strong은 같은 초록의 근거가 아닌 문장
    assert sents.chunks[strong.sent].doc_id == "d1" and sents.chunks[strong.sent].sent_ids != (0,)
    # weak은 정답 초록이 아닌 곳에서
    assert all(sents.chunks[p.sent].doc_id != "d1" for p in pairs if p.kind == "weak")
    assert [p.slot for p in pairs if p.kind == "weak"] == [0, 1]


def test_features_shape() -> None:
    q = np.eye(3, 4)  # (질문 3, 차원 4)
    s = np.ones((5, 4)) / 2  # (문장 5, 차원 4)
    pairs = [js.Pair(0, 1, 1, "positive"), js.Pair(2, 4, 0, "weak")]
    x = js.features(q, s, pairs)
    assert x.shape == (2, 8)  # [q * s, |q - s|]
    assert np.allclose(x[0], [0.5, 0, 0, 0, 0.5, 0.5, 0.5, 0.5])


def test_overlap_ignores_stopwords() -> None:
    sents = js.Sentences.from_docs(DOCS)
    pairs = [js.Pair(0, sents.index[("d1", 0)], 1, "positive")]  # aspirin, fever가 겹친다
    pairs.append(js.Pair(0, sents.index[("d1", 1)], 0, "strong"))  # 겹치는 내용어가 없다
    assert js.overlap_predict([QUERY], sents, pairs).tolist() == [1, 0]


def test_ppi_example() -> None:
    # docstring 예: judge가 늘 1이고 사람 라벨이 반만 1이면 1 - 0.5 = 0.5
    judge = np.ones(10, dtype=int)
    est = js.ppi(judge, np.array([0, 1, 2, 3]), np.array([1.0, 0.0, 1.0, 0.0]))
    assert est.value == 0.5
    assert est.low < 0.5 < est.high


def test_ppi_perfect_judge() -> None:
    # judge가 사람과 늘 같으면 보정이 0이고, 추정은 judge 평균(라벨 없는 곳)이다
    judge = np.array([1, 0, 1, 1, 0, 1, 0, 1])
    labeled = np.array([0, 1, 2])
    est = js.ppi(judge, labeled, judge[labeled].astype(float))
    assert est.value == judge[3:].mean()
