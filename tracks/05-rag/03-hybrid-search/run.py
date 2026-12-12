"""03-hybrid-search 실행: 글의 문서 5개 예제와 SciFact에서 RRF, min-max 가중 합을 본다.

예
  python run.py toy        # 문서 5개: TF-IDF, BM25, Dense, RRF, 가중 합의 순위와 nDCG@3
  python run.py alpha      # 문서 5개: alpha를 바꿀 때 1위가 바뀌는 자리
  python run.py scifact    # train으로 k와 alpha를 고르고 dev를 채점 -> results/*.csv (CPU 약 15초)
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "shared"), str(HERE.parent / "01-bm25")]

import hybrid_toy as toy  # noqa: E402
from hybrid import RRF_K, crossover_alpha, order_by, rrf_scores  # noqa: E402

ALPHA_SHOW = (0, 0.25, 0.5, 0.7, 0.75, 1)  # 글의 alpha 표와 같은 값


def show_toy() -> None:
    """점수 표, RRF 표, 다섯 방식의 nDCG@3와 후보 3개·4개 다시 놓기."""
    bm25, dense = toy.bm25(), toy.dense_dot()
    rb, rd = toy.ranks(bm25), toy.ranks(dense)
    fused, fused1 = rrf_scores([rb, rd]), rrf_scores([rb, rd], k=1)
    print("문서  TF-IDF   BM25  내적  BM25순위 Dense순위  RRF(k=60)  RRF(k=1)")
    for d in toy.DOCS:
        print(
            f"{d}   {toy.tfidf()[d]:6.2f} {bm25[d]:6.2f} {dense[d]:5.2f} {rb[d]:>8} {rd[d]:>9}"
            f" {fused[d]:10.4f} {fused1[d]:9.2f}"
        )
    print(f"D1/D4 비율 k=60 {fused['D1'] / fused['D4']:.3f}, k=1 {fused1['D1'] / fused1['D4']:.3f}")
    print("\n방식      순서            nDCG@3  Recall@3  후보3개 다시  후보4개 다시")
    for name, order in toy.orders().items():
        print(
            f"{name:<8} {' '.join(order)}  {toy.ndcg(order):.2f}    {toy.recall(order):.2f}"
            f"      {toy.ndcg(toy.rerank_oracle(order, 3)):.2f}        "
            f"{toy.ndcg(toy.rerank_oracle(order, 4)):.2f}"
        )


def show_alpha() -> None:
    """alpha별 순서, D1·D4 점수, 두 교차점."""
    for alpha in ALPHA_SHOW:
        s = toy.weighted(alpha)
        print(f"alpha {alpha:<4}  {' '.join(order_by(s))}  D1 {s['D1']:.4f}  D4 {s['D4']:.4f}")
    nd = toy.weighted(1.0)
    nb = toy.weighted(0.0)
    d1_d4 = crossover_alpha(nd["D1"], nb["D1"], nd["D4"], nb["D4"])
    d2_d3 = crossover_alpha(nd["D2"], nb["D2"], nd["D3"], nb["D3"])
    print(f"D1과 D4가 뒤집히는 alpha {d1_d4:.4f}, D2와 D3은 {d2_d3:.3f}")


def write_csv(out: Path, rows: list[dict]) -> None:
    """rows를 소수 넷째 자리로 CSV에 쓴다."""
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows
        )
    print(f"{len(rows)}행을 {out.relative_to(HERE)}에 썼다")


def show_scifact() -> None:
    """train으로 고르고 dev로 채점한다. 세 CSV: 훑기 전체, dev 요약, reranker 상한."""
    import hybrid_scifact as hs
    from eval_metrics import evaluate

    docs, train, dev = hs.load_all()
    sweep = hs.sweep(train, docs) + hs.sweep(dev, docs)
    write_csv(HERE / "results" / "hybrid_sweep.csv", sweep)
    k = hs.best_param(sweep, "rrf")
    a_all, a_top = hs.best_param(sweep, "minmax-all"), hs.best_param(sweep, "minmax-top")
    runs = {
        "BM25": hs.to_run(dev.bm25, docs, dev.queries),
        "bge-small cosine": hs.to_run(dev.dense, docs, dev.queries),
        "RRF k=60": hs.rrf_run(dev, docs, RRF_K),
        f"RRF k={k} (train)": hs.rrf_run(dev, docs, k),
        f"min-max all alpha={a_all} (train)": hs.weighted_run(dev, docs, a_all, "all"),
        f"min-max top alpha={a_top} (train)": hs.weighted_run(dev, docs, a_top, "top"),
    }
    summary = [{"method": m, **evaluate(run, dev.qrels)} for m, run in runs.items()]
    for row in summary:
        print({key: round(v, 4) if isinstance(v, float) else v for key, v in row.items()})
    write_csv(HERE / "results" / "hybrid_scifact.csv", summary)
    write_csv(HERE / "results" / "hybrid_ceiling.csv", hs.ceiling_rows(runs, dev.qrels))
    print("상위 100개에 정답이 없는 dev 질문 수:", hs.miss_counts(dev, docs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=["toy", "alpha", "scifact"])
    args = parser.parse_args()
    {"toy": show_toy, "alpha": show_alpha, "scifact": show_scifact}[args.what]()


if __name__ == "__main__":
    main()
