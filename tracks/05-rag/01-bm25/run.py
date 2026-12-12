"""01-bm25 실행: 글의 예제(toy)나 SciFact에서 BM25 점수와 순위를 본다.

예
  python run.py toy                  # 문서 다섯 개의 단어별 점수, BM25와 TF-IDF 순위
  python run.py toy --b 0            # 길이 보정을 끄면 D2가 2위로
  python run.py scifact              # SciFact 질문 300개의 nDCG@10, recall@10, recall@100
  python run.py scifact --grid       # k1 x b 25개 설정을 훑고 results/bm25_scifact_grid.csv에 쓴다
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "shared")]  # 이 lesson과 공용 폴더

from bm25 import K1, B, rank_of, tfidf_scores  # noqa: E402
from bm25_toy import DOC_NAMES, QUERY, toy_index  # noqa: E402


def show_toy(k1: float, b: float) -> None:
    """단어별 점수, BM25 합과 순위, TF-IDF 합과 순위를 표로 찍는다."""
    index = toy_index(k1=k1, b=b)
    bm25 = index.scores(QUERY)
    tfidf = tfidf_scores(index, QUERY)
    rb, rt = rank_of(bm25, DOC_NAMES), rank_of(tfidf, DOC_NAMES)
    print(f"k1={k1}, b={b}, avgdl={index.avgdl}")
    print("문서 길이 " + " ".join(f"{w:>5}" for w in QUERY) + "  BM25 순위 TF-IDF 순위")
    parts = [index.term_scores(w) for w in QUERY]
    for i, d in enumerate(DOC_NAMES):
        cols = " ".join(f"{p[i]:5.2f}" for p in parts)
        print(
            f"{d}  {index.doc_len[i]:4.0f} {cols}  {bm25[i]:4.2f} {rb[d]:3d}  {tfidf[i]:5.2f} {rt[d]:3d}"
        )


def show_scifact(k1: float, b: float, grid: bool) -> None:
    """SciFact를 받아(처음 한 번) 채점한다. grid면 25개 설정을 CSV로 남긴다."""
    from bm25_scifact import bm25_run, build_index, grid_search
    from eval_metrics import evaluate
    from scifact import load_corpus, load_queries, qrels

    docs, queries = load_corpus(), load_queries()
    if not grid:
        run = bm25_run(build_index(docs, k1=k1, b=b), docs, queries)
        scores = {k: round(v, 4) for k, v in evaluate(run, qrels(queries)).items()}
        print(scores)
        if (k1, b) == (K1, B):  # 기본값일 때만 트랙 비교표(00-overview)용 한 줄을 남긴다
            write_csv(HERE / "results" / "bm25_scifact.csv", [{"method": "BM25", **scores}])
        return
    rows = [{k: round(v, 4) for k, v in r.items()} for r in grid_search(docs, queries)]
    write_csv(HERE / "results" / "bm25_scifact_grid.csv", rows)


def write_csv(out: Path, rows: list[dict]) -> None:
    """rows를 CSV로 쓰고 lesson 폴더 기준 상대 경로를 찍는다."""
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)}행을 {out.relative_to(HERE)}에 썼다")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", choices=["toy", "scifact"])
    parser.add_argument("--k1", type=float, default=K1)
    parser.add_argument("--b", type=float, default=B)
    parser.add_argument("--grid", action="store_true", help="scifact에서 k1 x b를 훑는다")
    args = parser.parse_args()
    if args.data == "toy":
        show_toy(args.k1, args.b)
    else:
        show_scifact(args.k1, args.b, args.grid)


if __name__ == "__main__":
    main()
