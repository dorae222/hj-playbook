"""06-rag-evaluation 실행: 두 글의 예제, 논문 표, SciFact judge 실험.

예
  python run.py ares       # 뉴스 chunk 6개: 세 축 채점과 단어 겹침 judge -> results/ares_toy.csv
  python run.py selfrag    # Retrieve threshold와 critique 점수 -> results/selfrag_toy.csv
  python run.py papers     # ARES Table 1 평균, Self-RAG Figure 3(a)
  python run.py scifact    # judge 셋의 정확도와 시스템 점수 추정 -> results/*.csv (CPU 1분 안쪽)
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
]

import ares_toy as ares  # noqa: E402
import paper_tables as papers  # noqa: E402
import selfrag_toy as selfrag  # noqa: E402


def write_csv(out: Path, rows: list[dict]) -> None:
    """rows를 CSV로 쓴다. 실수는 소수 넷째 자리까지."""
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    print(f"{len(rows)}행을 {out.relative_to(HERE)}에 썼다")


def show_ares() -> None:
    """두 시스템의 세 축 점수와, 단어 겹침 judge가 짝 종류마다 맞힌 수."""
    rows = []
    for system in ares.SYSTEMS:
        s = ares.system_scores(system)
        print(system, s)
        rows.append({"system": system, **s})
    pairs = ares.judge_pairs()
    for kind, (ok, n) in ares.judge_accuracy(pairs).items():
        print(f"단어 겹침 judge, {kind}: {ok}/{n} 맞힘")
    for pos, neg in ares.unseparable(pairs):
        print(
            f"{pos.query}: 정답 chunk {pos.score:.3f} <= strong negative {neg.chunk} {neg.score:.3f}"
        )
    write_csv(HERE / "results" / "ares_toy.csv", rows)


def show_selfrag() -> None:
    """두 요청의 검색 여부와 후보 셋의 점수."""
    for q, (y, n) in selfrag.RETRIEVE_PROBS.items():
        r = selfrag.retrieve_ratio(y, n)
        print(f"{q}: 비율 {r:.2f} -> {'검색' if selfrag.should_retrieve(y, n) else '검색 안 함'}")
    rows = []
    for c in selfrag.CANDIDATES:
        rows.append(
            {"candidate": c.name, "p_segment": c.p_segment}
            | selfrag.critique(c)
            | {"score": selfrag.segment_score(c)}
        )
        print(rows[-1])
    print("고른 후보:", selfrag.pick())
    write_csv(HERE / "results" / "selfrag_toy.csv", rows)


def show_papers() -> None:
    for axis in ("context_relevance", "answer_relevance"):
        m = papers.ares_means(axis)
        print(
            axis, {k: round(v, 2) for k, v in m.items()}, f"ARES-RAGAS {m['ARES'] - m['RAGAS']:.2f}"
        )
    for r in papers.selfrag_rows():
        print(r)


def show_scifact() -> None:
    """train claim으로 judge 둘을 학습하고, dev에서 짝 정확도와 시스템 점수 추정을 쓴다."""
    import judge_scifact as js

    exp = js.prepare()
    acc = js.accuracy_rows(exp.judges, exp.dev_pairs)
    systems = js.system_rows(exp.judges, exp.systems)
    for r in acc + systems:
        print(r)
    write_csv(HERE / "results" / "judge_accuracy.csv", acc)
    write_csv(HERE / "results" / "system_cr.csv", systems)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=["ares", "selfrag", "papers", "scifact"])
    args = parser.parse_args()
    {"ares": show_ares, "selfrag": show_selfrag, "papers": show_papers, "scifact": show_scifact}[
        args.what
    ]()


if __name__ == "__main__":
    main()
