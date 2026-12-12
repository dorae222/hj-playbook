"""자르기, 붙이기, 근거 세기 함수의 불변식."""

from __future__ import annotations

import numpy as np
import pytest
from chunking import (
    ChunkSpec,
    chunk_doc,
    evidence_hit,
    evidence_recall,
    paste_budget,
    paste_top_k,
    stable_order,
    windows,
)

SENTS = ("aa.", "bbb.", "cccc.", "ddddd.")  # 3, 4, 5, 6자


@pytest.mark.parametrize(
    ("n", "size", "overlap", "want"),
    [
        (6, 2, 0, [(0, 1), (2, 3), (4, 5)]),
        (6, 2, 1, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]),  # 글의 겹치기: chunk 5개
        (5, 2, 0, [(0, 1), (2, 3), (4,)]),
        (5, 3, 1, [(0, 1, 2), (2, 3, 4)]),
        (0, 2, 0, []),
    ],
)
def test_windows(n, size, overlap, want) -> None:
    assert windows(n, size, overlap) == want


@pytest.mark.parametrize(("size", "overlap"), [(2, 1), (3, 1), (3, 2), (1, 0)])
def test_windows_cover_every_sentence(size, overlap) -> None:
    # 불변식: 모든 문장이 한 번 이상 들어가고, 이웃 chunk는 overlap개를 나눠 갖는다(마지막 짧은 chunk 빼고)
    w = windows(9, size, overlap)
    assert sorted({i for g in w for i in g}) == list(range(9))
    for a, b in zip(w, w[1:], strict=False):
        if len(b) == size:
            assert len(set(a) & set(b)) == overlap


def test_windows_rejects_bad_overlap() -> None:
    with pytest.raises(ValueError):
        windows(5, 2, 2)


def test_chunk_text_and_title() -> None:
    plain = chunk_doc("d", "T", SENTS, ChunkSpec(2))
    titled = chunk_doc("d", "T", SENTS, ChunkSpec(2, title=True))
    whole = chunk_doc("d", "T", SENTS, ChunkSpec(None))
    assert plain[0].text == "aa. bbb."
    assert titled[0].text == "T aa. bbb."
    assert [c.sent_ids for c in whole] == [(0, 1, 2, 3)]
    assert whole[0].text.startswith("T ")  # 문서 통째 chunk는 01·02의 문서 글과 같게 제목을 붙인다


def test_paste_top_k_counts_overlap_twice() -> None:
    chunks = chunk_doc("d", "", SENTS, ChunkSpec(2, overlap=1))
    p = paste_top_k(chunks, [0, 1], 2)
    assert p.sentences == {("d", 0), ("d", 1), ("d", 2)}
    assert p.chars == len("aa. bbb.") + len("bbb. cccc.")  # 겹친 "bbb."는 두 번 센다


def test_paste_budget_cuts_last_chunk_by_sentence() -> None:
    chunks = chunk_doc("d", "", SENTS, ChunkSpec(2))  # "aa. bbb."(8자), "cccc. ddddd."(12자)
    p = paste_budget(chunks, [0, 1], 14)
    # 8자 다음 12자는 넘치므로 "cccc."(5자)까지만: 13자, 문장 0, 1, 2
    assert p.sentences == {("d", 0), ("d", 1), ("d", 2)}
    assert p.chars == 13
    assert p.n_chunks == 2


def test_paste_budget_never_exceeds() -> None:
    chunks = chunk_doc("d", "Title", SENTS * 3, ChunkSpec(3, title=True))
    for budget in range(0, 60, 7):
        assert paste_budget(chunks, range(len(chunks)), budget).chars <= budget


def test_evidence_hit_needs_whole_group() -> None:
    evidence = {"d": ((1, 2),), "e": ((0,),)}
    assert not evidence_hit(frozenset({("d", 1)}), evidence)
    assert evidence_hit(frozenset({("d", 1), ("d", 2)}), evidence)
    assert evidence_hit(frozenset({("e", 0)}), evidence)
    assert evidence_recall(frozenset({("d", 1)}), evidence) == pytest.approx(1 / 3)


def test_stable_order_keeps_index_order_on_ties() -> None:
    s = np.array([1.0, 2.0, 1.0, 2.0, 0.0])
    assert stable_order(s).tolist() == [1, 3, 0, 2, 4]
    assert stable_order(s, 3).tolist() == [1, 3, 0]
