"""02-dense-similarity 실행: 거리 세 가지와 벡터 압축을 글의 예제와 SciFact에서 본다.

예
  python run.py distance     # 2차원 q와 A, B, C: L2, 내적, cosine 순위가 셋 다 다르다
  python run.py shrink       # 8차원 예제: 앞 4차원, int8, binary에서 순위
  python run.py sizes        # 벡터 하나와 문서 100만 개의 크기 표
  python run.py scifact      # bge-small로 SciFact: 거리 6행, 압축 8행 -> results/*.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "shared"), str(HERE.parent / "01-bm25")]

from compress import index_size_text, same_bits, to_bits, to_int8, truncate, vector_bytes  # noqa: E402
from dense_toy import (  # noqa: E402
    DIST_DOCS,
    DIST_Q,
    N_DOCS_INDEX,
    SHRINK_KEEP,
    SIZE_ROWS,
    shrink_unit,
    unit,
)
from similarity import angle_degrees, cosine, inner_product, l2_distance, names_in_order  # noqa: E402


def show_distance() -> None:
    """정규화 전과 후의 L2, 내적, cosine 표와 순위."""
    names = list(DIST_DOCS)
    for title, q, docs in (
        ("길이를 맞추기 전", DIST_Q, DIST_DOCS),
        ("길이를 모두 1로 맞춘 뒤", unit(DIST_Q), {k: unit(v) for k, v in DIST_DOCS.items()}),
    ):
        mat = np.stack([docs[n] for n in names])
        l2, ip, cs = l2_distance(q, mat), inner_product(q, mat), cosine(q, mat)
        print(f"== {title}")
        for i, n in enumerate(names):
            print(
                f"{n}  길이 {np.linalg.norm(mat[i]):.4f}  L2 {l2[i]:.4f}  내적 {ip[i]:7.4f}  cos {cs[i]:.4f}"
            )
        print(
            "L2 순서:",
            names_in_order(-l2, names),
            " 내적 순서:",
            names_in_order(ip, names),
            " cosine 순서:",
            names_in_order(cs, names),
        )
    qn = unit(DIST_Q)
    print("각도(도):", ", ".join(f"{k} {angle_degrees(qn, v):.1f}" for k, v in DIST_DOCS.items()))


def show_shrink() -> None:
    """8차원, 앞 4차원, int8, binary에서 점수와 순위."""
    q, docs = shrink_unit()
    names = list(docs)
    mat = np.stack([docs[n] for n in names])
    q4, m4 = truncate(q, SHRINK_KEEP), truncate(mat, SHRINK_KEEP)
    q8, m8 = to_int8(q4).astype(float), to_int8(m4).astype(float)
    for title, s in (
        ("8차원 float32", cosine(q, mat)),
        ("앞 4차원 float32", cosine(q4, m4)),
        ("앞 4차원 int8", cosine(q8, m8)),
    ):
        print(
            f"[{title}] " + ", ".join(f"{n} {v:.3f}" for n, v in zip(names, s, strict=True)),
            " 순위:",
            names_in_order(s, names),
        )
    print("int8 질문", to_int8(q4).tolist(), " A", to_int8(m4[0]).tolist())
    for n_dim in (8, SHRINK_KEEP):
        same = same_bits(to_bits(q[:n_dim]), to_bits(mat[:, :n_dim]))
        print(
            f"[앞 {n_dim}차원 binary] 같은 비트 "
            + ", ".join(f"{n} {int(v)}/{n_dim}" for n, v in zip(names, same, strict=True))
        )


def show_sizes() -> None:
    """벡터 하나의 byte와 문서 100만 개의 크기."""
    for name, dim, dtype in SIZE_ROWS:
        b = vector_bytes(dim, dtype)
        print(f"{name:<36} {b:>8,.0f} byte  100만 개 {index_size_text(b * N_DOCS_INDEX):>9}")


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
    """bge-small 벡터로 거리 6행, 압축 8행을 채점하고 CSV로 남긴다."""
    from dense_scifact import compress_rows, embed_scifact, metric_rows
    from scifact import load_corpus, load_queries

    docs, queries = load_corpus(), load_queries()
    q, d = embed_scifact(docs, queries)
    metrics = metric_rows(q, d, docs, queries)
    compress = compress_rows(q, d, docs, queries)
    for r in metrics + compress:
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    write_csv(HERE / "results" / "dense_metrics.csv", metrics)
    write_csv(HERE / "results" / "dense_compress.csv", compress)
    best = next(r for r in metrics if (r["vectors"], r["metric"]) == ("unit", "cosine"))
    summary = {k: v for k, v in best.items() if k not in ("vectors", "metric")}
    write_csv(HERE / "results" / "dense_scifact.csv", [{"method": "bge-small cosine", **summary}])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=["distance", "shrink", "sizes", "scifact"])
    args = parser.parse_args()
    {
        "distance": show_distance,
        "shrink": show_shrink,
        "sizes": show_sizes,
        "scifact": show_scifact,
    }[args.what]()


if __name__ == "__main__":
    main()
