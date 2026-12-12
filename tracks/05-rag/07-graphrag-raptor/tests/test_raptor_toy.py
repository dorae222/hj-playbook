"""RAPTOR 글의 예제 숫자: tree 모양, cosine 순서, 세 방법이 300 token에 담는 것."""

from __future__ import annotations

import pytest
import raptor_toy as rt


@pytest.fixture(scope="module")
def tree() -> dict[str, rt.Node]:
    return rt.build_tree()


def test_tree_shape(tree: dict[str, rt.Node]) -> None:
    # 글: chunk 6개가 cluster 셋(c1·c2, c3·c4, c5·c6)으로 묶이고 그 위에 r 하나. 노드 10개
    assert len(tree) == 10
    assert [tree[s].kids for s in ("s1", "s2", "s3")] == [["c1", "c2"], ["c3", "c4"], ["c5", "c6"]]
    assert tree["r"].kids == ["s1", "s2", "s3"] and tree["r"].layer == 2
    assert len(tree["r"].events) == 6  # 글: r 하나가 여섯 사건을 모두 담는다


def test_summary_vectors(tree: dict[str, rt.Node]) -> None:
    # 글: 요약 노드의 벡터는 자식 벡터의 평균(여기서는 그 방향). run.py raptor가 찍는 값
    assert tree["s1"].vec.round(3).tolist() == [0.973, 0.0, 0.23]
    assert tree["r"].vec.round(3).tolist() == [0.523, 0.426, 0.738]


def test_theme_cosines(tree: dict[str, rt.Node]) -> None:
    # 글: 높은 순서 r 0.974  c4 0.816  c2 0.775  s2 0.754  c5 0.730  s1 0.695
    s = rt.scores(tree, rt.QUERIES["theme"][1])
    top = sorted(s, key=lambda n: -s[n])[:6]
    assert top == ["r", "c4", "c2", "s2", "c5", "s1"]
    assert [round(s[n], 3) for n in top] == [0.974, 0.816, 0.775, 0.754, 0.730, 0.695]


def test_detail_cosines(tree: dict[str, rt.Node]) -> None:
    # 글: 마법 질문 (1, 3, 0)에서 cosine 유사도는 c3이 0.949, r이 0.570
    s = rt.scores(tree, rt.QUERIES["detail"][1])
    assert (round(s["c3"], 3), round(s["r"], 3)) == (0.949, 0.570)
    assert max(s, key=s.get) == "c3"


def test_theme_methods(tree: dict[str, rt.Node]) -> None:
    # 글: chunk만 검색 ['c4', 'c2', 'c5'] token 300 사건 3/6, collapsed tree ['r', 'c4'] token 230 사건 6/6
    q = rt.QUERIES["theme"][1]
    flat, col = rt.flat(tree, q), rt.collapsed(tree, q)
    assert (flat.nodes, flat.tokens, len(flat.events)) == (("c4", "c2", "c5"), 300, 3)
    assert (col.nodes, col.tokens, len(col.events)) == (("r", "c4"), 230, 6)


def test_detail_collapsed_picks_chunk_first(tree: dict[str, rt.Node]) -> None:
    # 글: 마법 질문에서 collapsed tree가 고르는 것은 c3과 s2(그림 설명)
    r = rt.collapsed(tree, rt.QUERIES["detail"][1])
    assert r.nodes == ("c3", "s2") and r.tokens == 230


def test_traversal(tree: dict[str, rt.Node]) -> None:
    # 글: 줄거리 질문은 r, s2, c4, 마법 질문은 r, s2, c3. token은 360개, r과 s2가 260 token을 먼저 쓴다
    theme = rt.traversal(tree, rt.QUERIES["theme"][1])
    detail = rt.traversal(tree, rt.QUERIES["detail"][1])
    assert theme.nodes == ("r", "s2", "c4") and detail.nodes == ("r", "s2", "c3")
    assert theme.tokens == detail.tokens == 360
    assert tree["r"].tokens + tree["s2"].tokens == 260


def test_method_rows_match_csv_shape(tree: dict[str, rt.Node]) -> None:
    # results/raptor_toy.csv: 질문 2 x 방법 3 = 6행
    rows = rt.method_rows(tree)
    assert len(rows) == 6
    assert [r["events"] for r in rows] == [3, 2, 6, 3, 6, 6]
