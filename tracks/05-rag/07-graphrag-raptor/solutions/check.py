"""07-graphrag-raptor 과제의 답을 코드로 확인한다. lesson 폴더에서 `python -m solutions.check`.

과제 3은 SciFact와 bge-small 문장 벡터 캐시가 필요하다(run.py scifact를 먼저 돌린다). CPU로 1분 안쪽.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
TRACK = HERE.parent
sys.path[:0] = [
    str(HERE),
    str(TRACK / "shared"),
    str(TRACK / "01-bm25"),
    str(TRACK / "05-chunking"),
    str(TRACK / "06-rag-evaluation"),
]

import graph_toy as gt  # noqa: E402
import raptor_toy as rt  # noqa: E402


def check_budgets() -> None:
    """과제 1: 예산 100/200/400에서 사건 수, chunk만으로 여섯 사건을 담는 예산, 겹치는 노드."""
    tree = rt.build_tree()
    theme, detail = rt.QUERIES["theme"][1], rt.QUERIES["detail"][1]
    got = {
        b: (len(rt.flat(tree, theme, b).events), len(rt.collapsed(tree, theme, b).events))
        for b in (100, 200, 400)
    }
    print("과제 1-1: 예산 -> (chunk만, collapsed tree) 사건 수", got)
    assert got == {100: (1, 1), 200: (2, 6), 400: (4, 6)}
    need = next(b for b in range(100, 700, 100) if len(rt.flat(tree, theme, b).events) == 6)
    print(f"과제 1-2: chunk만 검색은 예산 {need}에서 여섯 사건을 다 담는다")
    assert need == 600
    r = rt.collapsed(tree, detail, 400)
    print(f"과제 1-3: 마법 질문 400 -> {r.nodes}, 사건 {len(r.events)}개")
    assert r.nodes == ("c3", "s2", "c4") and len(r.events) == 2


def check_resolution() -> None:
    """과제 2: resolution 0.25 -> 2개, 1.0 -> 3개, 2.0 -> 6개. modularity는 1.0에서 가장 높다."""
    w = gt.edge_weights()
    got = {}
    for res in (0.25, 1.0, 2.0):
        groups = gt.community_groups(w, res)
        part = {n: str(i) for i, g in enumerate(groups) for n in g}
        got[res] = (len(groups), round(gt.modularity(w, part), 3))
        print(f"과제 2: resolution {res} -> community {got[res][0]}개, modularity {got[res][1]}")
    assert got == {0.25: (2, 0.42), 1.0: (3, 0.494), 2.0: (6, 0.412)}


def check_cluster_size() -> None:
    """과제 3: 묶음 크기 2/3/5에서 1,500자 evidence_hit."""
    import raptor_scifact as rs
    from judge_scifact import Sentences, query_vectors
    from scifact import load_corpus, load_queries

    docs = load_corpus()
    sents = Sentences.from_docs(docs)
    vecs = sents.vectors()
    dev = load_queries(split="dev")
    keep = [i for i, q in enumerate(dev) if q.evidence]
    qs, qv = [dev[i] for i in keep], query_vectors(dev, "dev")[keep]
    got = {}
    for per in (2, 3, 5):
        rs.SENTS_PER_CLUSTER = per  # n_clusters가 부를 때마다 읽는 모듈 상수
        idx = rs.indexes(rs.build_tree(docs, sents.chunks, vecs))[1:3]  # 묶음만, 문장+묶음
        got[per] = tuple(
            round(rs.score_index(ix, qs, qv, rs.BUDGET)["evidence_hit"], 4) for ix in idx
        )
        print(f"과제 3: 문장 {per}개에 묶음 하나 -> 묶음만 {got[per][0]}, 문장+묶음 {got[per][1]}")
    rs.SENTS_PER_CLUSTER = 3
    assert got == {2: (0.6915, 0.7181), 3: (0.6543, 0.7394), 5: (0.6117, 0.7181)}


def main() -> None:
    check_budgets()
    check_resolution()
    check_cluster_size()
    print("모든 답이 맞다")


if __name__ == "__main__":
    main()
