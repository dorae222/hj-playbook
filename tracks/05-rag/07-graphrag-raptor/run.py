"""07-graphrag-raptor 실행: 두 글의 예제, 논문 표, SciFact에서 RAPTOR 층 더하기.

예
  python run.py raptor     # chunk 6개 tree와 세 검색 방법 -> results/raptor_toy.csv
  python run.py graphrag   # chunk 8개 graph, community, vector RAG -> results/graphrag_*.csv
                           # (처음이면 all-mpnet-base-v2 약 420MB를 받는다)
  python run.py papers     # RAPTOR Table 1·2·18, GraphRAG Table 2·3·6
  python run.py scifact    # 문장·묶음·문서 층의 index 넷 -> results/raptor_scifact*.csv (CPU 1분 안쪽)
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACK = HERE.parent
sys.path[:0] = [
    str(HERE),
    str(TRACK / "shared"),
    str(TRACK / "01-bm25"),
    str(TRACK / "05-chunking"),
    str(TRACK / "06-rag-evaluation"),
]

import graph_toy as graph  # noqa: E402
import raptor_graphrag_tables as papers  # noqa: E402
import raptor_toy as raptor  # noqa: E402

WINDOWS = (20, 40, 60, 80, 100, 120, 152)  # 바꿔 볼 context window(token). 152는 chunk 8개 전체


def write_csv(out: Path, rows: list[dict]) -> None:
    """rows를 CSV로 쓴다. 실수는 소수 넷째 자리까지."""
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    print(f"{len(rows)}행을 {out.relative_to(HERE)}에 썼다")


def show_raptor() -> None:
    """tree의 요약 노드 벡터와, 두 질문 x 세 방법의 결과."""
    tree = raptor.build_tree()
    for name, node in tree.items():
        if node.kids:
            print(name, "자식", node.kids, "벡터", node.vec.round(3).tolist())
    rows = raptor.method_rows(tree)
    for r in rows:
        print(r)
    write_csv(HERE / "results" / "raptor_toy.csv", rows)


def community_rows() -> list[dict]:
    """community마다 entity, 요약 token, 두 질문의 map 점수."""
    part = graph.leiden(graph.edge_weights())
    tokens = graph.count_tokens(graph.SUMMARIES)
    return [
        {"community": c, "entities": "; ".join(sorted(n for n, p in part.items() if p == c))}
        | {"summary_tokens": tokens[c]}
        | {"global_score": graph.HELPFULNESS[graph.GLOBAL_Q][c]}
        | {"local_score": graph.HELPFULNESS[graph.LOCAL_Q][c]}
        for c in sorted(set(part.values()))
    ]


def vector_rows(sims: dict[str, dict[str, float]]) -> list[dict]:
    """질문 x chunk마다 cosine, 순위, token, 주제."""
    tokens = graph.count_tokens(graph.CHUNKS)
    rows = []
    for name, q in (("global", graph.GLOBAL_Q), ("local", graph.LOCAL_Q)):
        for rank, c in enumerate(graph.similarity_order(sims[q]), start=1):
            rows.append(
                {"query": name, "rank": rank, "chunk": c, "cosine": sims[q][c]}
                | {"tokens": tokens[c], "theme": graph.THEMES[c]}
            )
    return rows


def window_rows(sims: dict[str, float]) -> list[dict]:
    """전체 질문에서 window 크기마다 넣은 chunk와 주제 수."""
    tokens = graph.count_tokens(graph.CHUNKS)
    order = graph.similarity_order(sims)
    rows = []
    for size in WINDOWS:
        w = graph.fill_window(order, tokens, size)
        rows.append(
            {"window": size, "chunks": " ".join(w.chunks), "tokens": w.tokens}
            | {"themes": "; ".join(w.themes), "n_themes": len(w.themes)}
        )
    return rows


def show_graphrag() -> None:
    weights = graph.edge_weights()
    part = graph.leiden(weights)
    print(
        f"entity {len(part)}, edge {len(weights)}, modularity {graph.modularity(weights, part):.3f}"
    )
    print("chunk가 정보를 주는 community:", graph.chunk_cover(part))
    for q, help_ in graph.HELPFULNESS.items():
        print(q, "reduce 순서", graph.map_reduce_order(help_))
    print("win rate(6승 2무 2패):", graph.win_rate(6, 2, 2))
    sims = graph.mpnet_similarities([graph.GLOBAL_Q, graph.LOCAL_Q])
    vectors, windows = vector_rows(sims), window_rows(sims[graph.GLOBAL_Q])
    for r in windows:
        print(r)
    write_csv(HERE / "results" / "graphrag_toy.csv", community_rows())
    write_csv(HERE / "results" / "graphrag_vector.csv", vectors)
    write_csv(HERE / "results" / "graphrag_window.csv", windows)


def show_papers() -> None:
    for f in (
        papers.raptor_rows,
        papers.summary_share_rows,
        papers.tokens_rows,
        papers.win_rate_rows,
        papers.claims_rows,
    ):
        print(f"--- {f.__name__}")
        for r in f():
            print(r)


def show_scifact() -> None:
    """index 넷 x 예산 셋, 그리고 1,500자에서 여러 문장 근거 claim만 본 결과."""
    import raptor_scifact as rs

    idx, queries, q_vecs, tree = rs.prepare()
    n = len(tree.clusters)
    print(f"묶음 노드 {n:,}개, 평균 {sum(len(c.sent_ids) for c in tree.clusters) / n:.2f}문장")
    budget, subset = rs.budget_rows(idx, queries, q_vecs), rs.subset_rows(idx, queries, q_vecs)
    for r in budget + subset:
        print(r)
    write_csv(HERE / "results" / "raptor_scifact.csv", budget)
    write_csv(HERE / "results" / "raptor_scifact_subset.csv", subset)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=["raptor", "graphrag", "papers", "scifact"])
    args = parser.parse_args()
    {
        "raptor": show_raptor,
        "graphrag": show_graphrag,
        "papers": show_papers,
        "scifact": show_scifact,
    }[args.what]()


if __name__ == "__main__":
    main()
