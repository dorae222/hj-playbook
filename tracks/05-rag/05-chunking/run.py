"""05-chunking 실행: 두 글의 예제와 SciFact에서 chunk 크기·겹침·제목을 바꿔 본다.

예
  python run.py rag        # 문서 세 개: p(y|x)와 index 바꿔 끼우기
  python run.py toy        # 여섯 문장 규정: chunk 크기와 겹침에 따라 prompt에 붙는 문장
  python run.py scifact    # 근거 문장이 prompt에 들어가는 비율 -> results/*.csv (CPU 처음 15분쯤)
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "shared"), str(HERE.parent / "01-bm25")]

import chunk_toy as toy  # noqa: E402
from chunking import ChunkSpec  # noqa: E402

TOY_SPECS = (ChunkSpec(1), ChunkSpec(2), ChunkSpec(3), ChunkSpec(2, overlap=1))  # 글의 네 가지


def show_rag() -> None:
    """두 index에서 고른 문서, p(z|x), p(y|x), 답과 실제 index의 크기."""
    for name, index in (("2024년 index", toy.INDEX_2024), ("2025년 index", toy.INDEX_2025)):
        r = toy.rag_sequence(index)
        p_y = ", ".join(f"{a} {v:.4f}" for a, v in zip(toy.ANSWERS, r.p_y, strict=True))
        print(f"{name}: top {r.top}, p(z|x) {r.p_z.round(4)}, p(y|x) [{p_y}] -> {r.answer}")
    v = toy.index_values()
    print(f"index 값 {v['index_values']:,}개, BART-large의 {v['ratio_to_bart']:.1f}배")


def toy_rows() -> list[dict]:
    """글의 표: chunk 크기·겹침마다 점수, 붙은 문장, 답 문장, 붙은 글자, chunk 수."""
    rows = []
    for spec in TOY_SPECS:
        r = toy.toy_round(spec)
        sents = sorted({s + 1 for c in r.picked for s in r.chunk_sents[c]})
        rows.append(
            {
                "chunking": spec.name,
                "chunks": len(r.chunk_sents),
                "scores": " ".join(map(str, r.scores)),
                "pasted_sentences": " ".join(map(str, sents)),
                "has_answer": r.has_answer,
                "chars": r.pasted.chars,
            }
        )
    return rows


def write_csv(out: Path, rows: list[dict]) -> None:
    """rows를 CSV로 쓴다. 실수는 소수 넷째 자리까지."""
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    print(f"{len(rows)}행을 {out.relative_to(HERE)}에 썼다")


def show_toy() -> None:
    rows = toy_rows()
    for r in rows:
        print(r)
    write_csv(HERE / "results" / "chunk_toy.csv", rows)


def show_scifact() -> None:
    """SPECS마다 자르고 두 검색기로 붙인 결과를 results/chunk_scifact.csv에 쓴다."""
    import chunk_scifact as cs
    from scifact import load_corpus, load_queries

    docs = load_corpus()
    queries = cs.evidence_queries(load_queries(split="dev"))
    rows = []
    for spec in cs.SPECS:
        rows += cs.spec_rows(docs, queries, spec)
        print(spec.name, "title" if spec.title else "", "끝", flush=True)
    write_csv(HERE / "results" / "chunk_scifact.csv", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=["rag", "toy", "scifact"])
    args = parser.parse_args()
    {"rag": show_rag, "toy": show_toy, "scifact": show_scifact}[args.what]()


if __name__ == "__main__":
    main()
