"""04-reranker 실행: 글의 예제와 SciFact에서 상위 후보를 cross-encoder로 다시 매긴다.

예
  python run.py toy          # 질문 하나·문서 넷: cosine과 reranker 점수, 모델에 넣는 횟수, 논문 표
  python run.py contrastive  # 짝 네 쌍: temperature, InfoNCE 학습, mask, multi-positive
  python run.py scifact      # 앞 단계 상위 n개를 MiniLM으로 다시 매김 -> results/*.csv (CPU 처음 몇 분)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACK = HERE.parent
sys.path[:0] = [
    str(HERE),
    str(TRACK / "shared"),
    str(TRACK / "01-bm25"),
    str(TRACK / "03-hybrid-search"),
]

import contrastive_toy as ct  # noqa: E402
import rerank_toy as rt  # noqa: E402
from rerank import model_calls  # noqa: E402

STEPS_SHOW = (0, 10, 20, 50, 100, 200)  # 글의 step 표와 같은 값
DOC_COUNTS = (4, 1_000_000)


def show_toy() -> None:
    """cosine과 reranker 점수, 모델에 넣는 횟수, 논문 표의 차이."""
    emb, rr = rt.embed_scores(), rt.rerank_scores()
    for k, title in rt.DOC_TITLES.items():
        y, n = rt.LOGITS[k]
        print(f"{k} {title:<18} cosine {emb[k]:.3f}  yes {y:+.1f} no {n:+.1f} -> {rr[k]:.3f}")
    print("cosine 순위", " > ".join(rt.ranking(emb)), "/ reranker 순위", " > ".join(rt.ranking(rr)))
    for n_docs in DOC_COUNTS:
        c = model_calls(n_docs)
        print(
            f"문서 {n_docs:>9,}개: embedding {c['embedding']}번, reranker {c['reranker']:,}번, "
            f"100개를 고른 뒤 {c['two-stage']}번"
        )
    for name, gain in rt.gains(rt.MTEB_R).items():
        print(f"MTEB-R {name:<24} {rt.MTEB_R[name]:.2f} ({gain:+.2f})")


def show_contrastive() -> None:
    """학습 전 표, temperature, step별 loss, 세 loss의 200 step 결과."""
    s0 = ct.cosine_table()
    print("학습 전 cosine (행 query, 열 후보)")
    for name, row in zip(ct.NAMES_Q, s0, strict=True):
        print(f"  {name:<14}", " ".join(f"{x:.2f}" for x in row))
    print(f"짝이 1위인 행 {ct.diagonal_hits(s0)}/4, mask가 빼는 열 {ct.mask_drops(s0)}")
    for tau in ct.TAUS:
        p1, p3 = ct.softmax(s0[0], tau), ct.softmax(s0[2], tau)
        print(
            f"tau {tau:<5} q1 정답 확률 {p1[0]:.3f}  q3 정답 {p3[2]:.3f} 대 강아지 사진 {p3[0]:.3f}"
        )
    for steps in STEPS_SHOW:
        s, _, _ = ct.train("InfoNCE", steps)
        print(
            f"steps {steps:3d}  평균 loss {ct.mean_loss(s):.3f}  맞힌 행 {ct.diagonal_hits(s)}/4"
            f"  짖는 강아지-강아지 클립 {s[0, 3]:.2f}"
        )
    for kind in ("InfoNCE", "mask", "multi"):
        s, du, _ = ct.train(kind, 200)
        print(
            f"{kind:<8} 200 step: 짖는 강아지-강아지 클립 {s[0, 3]:.2f}, 사진-클립 {du[0] @ du[3]:.2f}"
        )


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
    """MiniLM으로 다시 매긴 표와 요약, GPU 스크립트가 읽을 후보 파일."""
    import hybrid_scifact as hs
    import rerank_scifact as rs
    from scifact import data_dir, load_corpus

    docs = load_corpus()
    dev = hs.load_split("dev", docs)
    runs = rs.base_runs(dev, docs)
    pairs = rs.pairs_to_score(runs)
    (data_dir() / "rerank-candidates-dev.json").write_text(
        json.dumps({"runs": runs, "pairs": pairs})
    )
    score_fn, timing = rs.minilm_score_fn()
    scores = rs.cached_scores(
        "minilm-l6-scifact-dev",
        pairs,
        score_fn,
        {q.query_id: q.text for q in dev.queries},
        {d.doc_id: d.text for d in docs},
    )
    if timing:
        print(f"MiniLM: 짝 {timing['pairs']:,}개, {timing['seconds']:.0f}초")
    rows = rs.depth_rows(runs, scores, dev.qrels, "MiniLM-L6")
    for r in rows:
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    write_csv(HERE / "results" / "rerank_depth.csv", rows)
    write_csv(HERE / "results" / "rerank_scifact.csv", rs.summary_rows(runs, scores, dev.qrels))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=["toy", "contrastive", "scifact"])
    args = parser.parse_args()
    {"toy": show_toy, "contrastive": show_contrastive, "scifact": show_scifact}[args.what]()


if __name__ == "__main__":
    main()
