"""05-chunking 과제의 답을 코드로 확인한다. lesson 폴더에서 `python -m solutions.check`."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
TRACK = HERE.parent
sys.path[:0] = [str(HERE), str(TRACK / "shared"), str(TRACK / "01-bm25")]

import chunk_toy as toy  # noqa: E402
import numpy as np  # noqa: E402
from chunking import ChunkSpec  # noqa: E402


def check_more_k() -> None:
    """과제 1: k=3은 문장 1이 먼저 뽑혀 여전히 빠지고(57자), k=4에서야 들어간다(81자)."""
    got = {}
    for k in (2, 3, 4):
        r = toy.toy_round(ChunkSpec(1), k=k)
        got[k] = ([p + 1 for p in r.picked], r.has_answer, r.pasted.chars)
        print(f"과제 1: k={k} 붙는 문장 {got[k][0]}, 문장 3 {got[k][1]}, {got[k][2]}자")
    assert got == {2: ([2, 4], False, 41), 3: ([2, 4, 1], False, 57), 4: ([2, 4, 1, 3], True, 81)}


def check_stale_document() -> None:
    """과제 2: z1(새)과 z4(옛)가 점수 3으로 같아 p(z|x) 0.5씩, 두 답 모두 0.475."""
    index = {**toy.INDEX_2025, "z4": (toy.OLD_Z1, np.array([2, 1, 0]))}
    r = toy.rag_sequence(index)
    print(f"과제 2: top {r.top}, p(z|x) {r.p_z.round(4)}, p(y|x) {r.p_y.round(4)}")
    assert r.top == ["z1", "z4"]
    assert r.p_z.round(4).tolist() == [0.5, 0.5]
    assert r.p_y.round(4).tolist() == [0.475, 0.475]


def check_overlap_scifact() -> None:
    """과제 3: 1,500자에서 겹침 0, 1, 2 -> 0.6383, 0.6117, 0.5851. chunk 17,031 -> 21,651 -> 35,586."""
    import chunk_scifact as cs
    from scifact import load_corpus, load_queries

    docs = load_corpus()
    queries = cs.evidence_queries(load_queries(split="dev"))
    want = {0: (17_031, 0.6383), 1: (21_651, 0.6117), 2: (35_586, 0.5851)}
    for overlap, (n_chunks, hit) in want.items():
        rows = cs.spec_rows(docs, queries, ChunkSpec(3, overlap), (cs.BUDGET,), ("BM25",))
        row = next(r for r in rows if r["select"] == f"{cs.BUDGET} chars")
        print(
            f"과제 3: 세 문장, 겹침 {overlap}: chunk {row['index_chunks']:,}개,"
            f" 근거 묶음 {row['evidence_hit']:.4f}, 근거 문장 {row['evidence_recall']:.4f}"
        )
        assert (row["index_chunks"], round(row["evidence_hit"], 4)) == (n_chunks, hit)


if __name__ == "__main__":
    check_more_k()
    check_stale_document()
    check_overlap_scifact()
    print("모든 답이 맞다")
