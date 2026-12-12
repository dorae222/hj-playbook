"""04-reranker 과제의 답을 코드로 확인한다. lesson 폴더에서 `python -m solutions.check`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
TRACK = HERE.parent
sys.path[:0] = [
    str(HERE),
    str(TRACK / "shared"),
    str(TRACK / "01-bm25"),
    str(TRACK / "03-hybrid-search"),
]

import contrastive_toy as ct  # noqa: E402
import rerank_toy as rt  # noqa: E402

THRESHOLD_YES = 2.5  # 과제 1의 답: no 1.5 + C의 차이 1.0


def check_logit_threshold() -> None:
    """과제 1: yes logit이 2.5면 C와 같은 0.731, 그보다 크면 B가 C를 넘는다."""
    no_b = rt.LOGITS["B"][1]
    at = rt.rerank_scores({**rt.LOGITS, "B": (THRESHOLD_YES, no_b)})
    above = rt.rerank_scores({**rt.LOGITS, "B": (THRESHOLD_YES + 0.1, no_b)})
    print(
        f"과제 1: yes 2.5 -> B {at['B']:.3f}, C {at['C']:.3f} / yes 2.6 -> {' > '.join(rt.ranking(above))}"
    )
    assert round(at["B"], 3) == round(at["C"], 3) == 0.731
    assert rt.ranking(above) == ["A", "B", "C", "D"]


def check_temperature() -> None:
    """과제 2: 세 temperature 모두 4/4. 강아지 클립 cosine은 tau 1.0 -0.25, 0.1 0.32, 0.02 0.51."""
    expected = {1.0: (4, -0.25, 0.585), 0.1: (4, 0.32, 0.002), 0.02: (4, 0.51, 0.0)}
    saved = ct.TAU
    try:
        for tau, (hits, clip, loss) in expected.items():
            ct.TAU = tau
            s, _, _ = ct.train("InfoNCE", 200)
            got = (ct.diagonal_hits(s), round(float(s[0, 3]), 2), round(ct.mean_loss(s), 3))
            print(
                f"과제 2: tau {tau:<4} 맞힌 행 {got[0]}/4, 짖는 강아지-강아지 클립 {got[1]:.2f}, loss {got[2]:.3f}"
            )
            assert got == (hits, clip, loss)
    finally:
        ct.TAU = saved


def check_fuse_with_base() -> None:
    """과제 3: RRF로 섞으면 BM25 0.6819, bge-small 0.7153, hybrid 0.7265."""
    import hybrid_scifact as hs
    import rerank_scifact as rs
    from encoders import cache_path
    from eval_metrics import evaluate
    from hybrid import fuse_runs_rrf
    from rerank import rerank_run
    from scifact import load_corpus

    path = cache_path("minilm-l6-scifact-dev").with_suffix(".json")
    if not path.exists():
        print("과제 3: MiniLM 점수가 없다. python run.py scifact를 먼저 돌린다")
        return
    scores = json.loads(path.read_text())
    docs = load_corpus()
    dev = hs.load_split("dev", docs)
    expected = {"BM25": 0.6819, "bge-small cosine": 0.7153, "min-max top alpha=0.7": 0.7265}
    for base, run in rs.base_runs(dev, docs).items():
        reranked = rerank_run(run, scores, hs.DEPTH)
        fused = fuse_runs_rrf([run, reranked], k=60, depth=hs.DEPTH)
        vals = [evaluate(r, dev.qrels)["ndcg@10"] for r in (run, reranked, fused)]
        print(f"과제 3: {base:<22} 그대로 {vals[0]:.4f}  MiniLM {vals[1]:.4f}  섞음 {vals[2]:.4f}")
        assert round(vals[2], 4) == expected[base]


if __name__ == "__main__":
    check_logit_threshold()
    check_temperature()
    check_fuse_with_base()
    print("모든 답이 맞다")
