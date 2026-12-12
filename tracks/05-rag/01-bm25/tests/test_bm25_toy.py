"""글 「BM25: 단어로 찾는 검색은 무엇을 셀까?」의 예제 숫자를 지킨다.

글은 소수 둘째(일부 셋째) 자리까지 적는다. 그래서 비교는 그 자리의 반올림 오차(0.005, 0.0005)로 한다.
"""

from __future__ import annotations

import pytest
from bm25 import idf_lucene, idf_rsj, length_norm, rank_of, tf_part, tfidf_scores
from bm25_toy import DOC_NAMES, QUERY, toy_index

TWO = 0.005  # 소수 둘째 자리 반올림 오차
THREE = 0.0005  # 소수 셋째 자리


def test_avgdl_and_df():
    index = toy_index()
    # 글 "평균 길이 avgdl은 5.2": 문서 길이 3, 12, 4, 4, 3의 평균
    assert index.avgdl == pytest.approx(5.2)
    # 글의 df: 고양이 3, 사료 4, 추천 2
    assert [index.df(w) for w in QUERY] == [3, 4, 2]


def test_idf_of_query_words():
    index = toy_index()
    # 글의 idf 표: 고양이 0.539, 사료 0.288, 추천 0.875
    assert [index.idf(w) for w in QUERY] == pytest.approx([0.539, 0.288, 0.875], abs=THREE)


def test_rsj_idf_goes_negative_for_common_words():
    # 글이 Lucene 식을 쓰는 까닭: 원래 식은 df가 N의 절반을 넘으면 음수(사료 df 4 / N 5)
    assert idf_rsj(4, 5) < 0 < idf_lucene(4, 5)


def test_bm25_scores_and_ranks():
    index = toy_index()
    scores = index.scores(QUERY)
    # 글의 표: D1 2.06(1위), D2 1.01(3위), D3 1.28(2위), D4 0.60(4위), D5 0.35(5위)
    assert scores == pytest.approx([2.06, 1.01, 1.28, 0.60, 0.35], abs=TWO)
    assert rank_of(scores, DOC_NAMES) == {"D1": 1, "D3": 2, "D2": 3, "D4": 4, "D5": 5}


def test_d1_term_parts():
    index = toy_index()
    # 글: D1이 받은 점수는 고양이 0.65, 사료 0.35, 추천 1.06
    parts = [index.term_scores(w)[0] for w in QUERY]
    assert parts == pytest.approx([0.65, 0.35, 1.06], abs=TWO)


def test_tfidf_puts_long_d2_first():
    index = toy_index()
    scores = tfidf_scores(index, QUERY)
    # 글: TF-IDF(빈도 x ln(N/df))로는 D2 2.20이 1위, D1 1.65가 2위
    assert scores[1] == pytest.approx(2.20, abs=TWO)
    assert scores[0] == pytest.approx(1.65, abs=TWO)
    assert rank_of(scores, DOC_NAMES)["D2"] == 1


@pytest.mark.parametrize(
    ("doc_len", "f", "bracket", "part"),
    [
        (3, 1, 0.683, 1.209),  # 글: D1(길이 3)의 빈도 1 -> 괄호 0.683, 빈도 부분 1.209
        (12, 3, 1.981, 1.227),  # 글: D2(길이 12)의 빈도 3 -> 괄호 1.981, 빈도 부분 1.227
    ],
)
def test_length_bracket_by_hand(doc_len, f, bracket, part):
    assert length_norm(doc_len, 5.2) == pytest.approx(bracket, abs=THREE)
    assert tf_part(f, doc_len, 5.2) == pytest.approx(part, abs=THREE)


@pytest.mark.parametrize(
    ("b", "expected", "d2_rank"),
    [
        (0.0, [1.70, 1.30, 1.16], 2),  # 글: b = 0이면 D1 1.70, D2 1.30, D3 1.16이고 D2가 2위
        (1.0, [2.21, 0.95, 1.33], 3),  # 글: b = 1이면 D1 2.21, D2 0.95, D3 1.33
    ],
)
def test_changing_b(b, expected, d2_rank):
    scores = toy_index(b=b).scores(QUERY)
    assert scores[:3] == pytest.approx(expected, abs=TWO)
    assert rank_of(scores, DOC_NAMES)["D2"] == d2_rank


@pytest.mark.parametrize(
    ("k1", "expected"),
    [
        # 글의 k1 표(평균 길이 문서, 빈도 1, 2, 3, 10, 100)
        (0.5, [1.00, 1.20, 1.29, 1.43, 1.49]),
        (1.2, [1.00, 1.38, 1.57, 1.96, 2.17]),
        (2.0, [1.00, 1.50, 1.80, 2.50, 2.94]),
    ],
)
def test_saturation_table(k1, expected):
    values = [tf_part(f, 5.2, 5.2, k1=k1) for f in (1, 2, 3, 10, 100)]
    assert values == pytest.approx(expected, abs=TWO)
    # 글: 상한은 k1 + 1(1.5, 2.2, 3.0). 빈도를 아무리 키워도 넘지 않는다.
    assert tf_part(10**9, 5.2, 5.2, k1=k1) < k1 + 1
