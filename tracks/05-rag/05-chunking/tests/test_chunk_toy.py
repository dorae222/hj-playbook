"""RAG 글과 chunking 글의 예제 숫자를 지킨다."""

from __future__ import annotations

import chunk_toy as toy
import numpy as np
import pytest
from chunking import ChunkSpec


def test_rag_sequence_before_and_after_swap() -> None:
    # RAG 글의 표: p(z|x) 0.7311/0.2689, p(y|x) 주 2일 0.7386, 주 3일 0.1172 -> 답 주 2일
    before = toy.rag_sequence(toy.INDEX_2024)
    assert before.top == ["z1", "z3"]
    assert before.p_z.round(4).tolist() == [0.7311, 0.2689]
    assert before.p_y.round(4).tolist() == [0.7386, 0.1172]
    assert before.answer == "주 2일"
    # 글의 "바꾼 뒤" 행: z1 하나만 바꾸면 두 값이 자리를 바꿔 답이 주 3일
    after = toy.rag_sequence(toy.INDEX_2025)
    assert after.p_z.round(4).tolist() == [0.7311, 0.2689]  # 고르는 문서와 확률은 그대로
    assert after.p_y.round(4).tolist() == [0.1172, 0.7386]
    assert after.answer == "주 3일"


def test_rag_index_size() -> None:
    # RAG 글의 표: index 값 16,139,750,400개, BART-large 406M의 약 40배(39.8)
    v = toy.index_values()
    assert v["index_values"] == 16_139_750_400
    assert round(v["ratio_to_bart"], 1) == 39.8


def test_index_swap_table() -> None:
    # RAG 글의 표: 연도가 맞으면 70%, 68%, 어긋나면 12%, 4%
    t = toy.INDEX_SWAP
    assert (t["2016"]["2016"], t["2016"]["2018"], t["2018"]["2016"], t["2018"]["2018"]) == (
        70,
        12,
        4,
        68,
    )


@pytest.mark.parametrize(
    ("spec", "scores", "chars", "has_answer", "n_chunks"),
    [
        # chunking 글의 표: 한 문장씩 점수 1 2 1 2 0 0, 41자, 문장 3 빠짐
        (ChunkSpec(1), [1, 2, 1, 2, 0, 0], 41, False, 6),
        # 두 문장씩 점수 3 3 0, 83자, 문장 3 들어감
        (ChunkSpec(2), [3, 3, 0], 83, True, 3),
        # 세 문장씩 117자(문서 통째)
        (ChunkSpec(3), [4, 2], 117, True, 2),
        # 두 문장씩 한 문장 겹침: 점수 3 3 3 2 0, 86자, chunk 5개
        (ChunkSpec(2, overlap=1), [3, 3, 3, 2, 0], 86, True, 5),
    ],
)
def test_policy_rounds(spec, scores, chars, has_answer, n_chunks) -> None:
    r = toy.toy_round(spec)
    assert r.scores == scores
    assert r.pasted.chars == chars
    assert r.has_answer is has_answer
    assert len(r.chunk_sents) == n_chunks


def test_sentence_chunks_pick_two_and_four() -> None:
    # chunking 글: 한 문장씩 자르면 문장 2와 4가 뽑히고, 문장 3("이 한도")은 단어 수 [0, 1, 0]
    r = toy.toy_round(ChunkSpec(1))
    assert [p + 1 for p in r.picked] == [2, 4]
    assert r.counts[toy.ANSWER_SENT] == [0, 1, 0]


def test_prompts_match_post() -> None:
    # chunking 글의 두 prompt 블록
    two = toy.prompt(toy.toy_round(ChunkSpec(2)))
    assert two.splitlines()[2:4] == [
        "재택근무 규정은 다음과 같다. 재택근무는 주 2일까지 신청할 수 있다.",
        "단, 2025년부터 이 한도는 주 3일이다. 재택근무 장비는 주 1회 점검한다.",
    ]
    one = toy.prompt(toy.toy_round(ChunkSpec(1)))
    assert one.splitlines()[2:4] == [toy.POLICY[1], toy.POLICY[3]]
    assert one.splitlines()[-1] == toy.QUESTION


def test_question_not_in_document_still_pastes_k() -> None:
    # 글의 code 출력: "식대는 한 달에 얼마인가요"는 점수가 모두 0이어도 문장 1, 2(38자)를 붙인다
    r = toy.toy_round(ChunkSpec(1), keywords=("식대", "얼마"))
    assert r.scores == [0] * 6
    assert r.picked == [0, 1]
    assert r.pasted.chars == 38


def test_count_prefix_rule() -> None:
    # 단어 세기 규칙: 조각의 앞부분만 본다. "주 1회"의 "주"도 센다(문장 4가 점수 2를 받는 까닭)
    assert toy.count("재택근무", "재택근무 장비는 주 1회 점검한다.") == 1
    assert toy.count("주", "재택근무 장비는 주 1회 점검한다.") == 1
    assert toy.count("재택근무", toy.POLICY[toy.ANSWER_SENT]) == 0
    assert np.array_equal(toy.RAG_Q, [1, 1, 0])
