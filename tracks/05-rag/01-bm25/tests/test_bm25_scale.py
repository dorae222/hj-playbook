"""글 7절의 실제 규모(Wikipedia passage 21,015,324개)에서 idf 숫자를 지키고, index의 불변식을 본다."""

from __future__ import annotations

import pytest
from bm25 import BM25Index, idf_lucene, tf_part, tokenize
from bm25_toy import WIKI_DFS, WIKI_PASSAGES


def test_idf_at_wikipedia_scale():
    values = [idf_lucene(df, WIKI_PASSAGES) for df in WIKI_DFS]
    # 글의 표: df 1 -> 16.46, 10 -> 14.51, 1,000 -> 9.95, 100,000 -> 5.35, 절반 -> 0.69
    assert values == pytest.approx([16.46, 14.51, 9.95, 5.35, 0.69], abs=0.005)


def test_rare_word_once_beats_common_word_hundred_times():
    rare = idf_lucene(10, WIKI_PASSAGES)
    common = idf_lucene(WIKI_PASSAGES // 2, WIKI_PASSAGES)
    # 글: df 10 단어의 idf는 절반에 나온 단어의 20.9배(약 21배)
    assert rare / common == pytest.approx(20.9, abs=0.05)
    # 글: 평균 길이 passage에서 드문 단어 1번 14.51, 흔한 단어 100번 1.51
    assert rare * tf_part(1, 1, 1) == pytest.approx(14.51, abs=0.005)
    assert common * tf_part(100, 1, 1) == pytest.approx(1.51, abs=0.005)


def test_tokenize_splits_on_non_alnum():
    # 단어 나누기 규칙: 소문자, 영문자·숫자 덩어리. 하이픈과 문장부호에서 끊는다.
    assert tokenize("IL-6 levels, in 2019.") == ["il", "6", "levels", "in", "2019"]


def test_postings_invariants():
    index = BM25Index([["a", "b", "a"], ["b"], []])
    ids, tfs = index.postings["a"]
    # 불변식: 문서 번호와 빈도의 길이가 같고, 빈도는 1 이상
    assert list(ids) == [0] and list(tfs) == [2]
    assert index.df("b") == 2 and index.df("zzz") == 0
    # 질문에 같은 단어가 두 번 있어도 한 번으로 센다
    assert (index.scores(["a", "a"]) == index.scores(["a"])).all()
