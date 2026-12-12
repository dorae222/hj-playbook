"""06-rag-evaluation 과제의 답을 코드로 확인한다. lesson 폴더에서 `python -m solutions.check`."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
TRACK = HERE.parent
sys.path[:0] = [
    str(HERE),
    str(TRACK / "shared"),
    str(TRACK / "01-bm25"),
    str(TRACK / "05-chunking"),
]

import ares_toy as ares  # noqa: E402
import numpy as np  # noqa: E402
import selfrag_toy as sr  # noqa: E402


def check_threshold() -> None:
    """과제 1: 정답 짝 최솟값(t2 0.192) 아래, 0.167 이상에서 strong 4/9가 최대다."""
    pairs = ares.judge_pairs()
    lowest_pos = min(p.score for p in pairs["positive"])
    best = {}
    for th in sorted({0.0} | {p.score for v in pairs.values() for p in v}):
        if th >= lowest_pos:  # 문턱이 정답 짝 최솟값에 닿으면 t2를 놓친다
            break
        best[th] = sum(p.score <= th for p in pairs["strong"])
    top = max(best.values())
    lo = min(th for th, v in best.items() if v == top)
    print(f"과제 1: theta {lo:.3f} 이상 {lowest_pos:.3f} 미만에서 strong {top}/9, 정답 6/6")
    assert (round(lo, 3), round(lowest_pos, 3), top) == (0.167, 0.192, 4)


def check_weights() -> None:
    """과제 2: p(y1)=1이어도 1.675로 진다. weight를 0.0441배 아래로 줄이면 y1."""
    y1, y2 = sr.CANDIDATES[0], sr.CANDIDATES[1]
    f1 = sr.segment_score(dataclasses.replace(y1, p_segment=1.0))
    crit = {c.name: sr.segment_score(c) - c.p_segment for c in (y1, y2)}  # weight 1배의 critique 합
    w_star = (y1.p_segment - y2.p_segment) / (crit["y2"] - crit["y1"])
    print(f"과제 2: p(y1)=1이면 f {f1:.3f} < {sr.segment_score(y2):.3f}, 경계 w {w_star:.4f}")
    assert round(f1, 3) == 1.675 and round(w_star, 4) == 0.0441
    scale = lambda w: {k: v * w for k, v in sr.WEIGHTS.items()}  # noqa: E731
    assert sr.pick(weights=scale(0.045)) == "y2" and sr.pick(weights=scale(0.043)) == "y1"


def label_only_width(truth: np.ndarray, n: int, seed: int) -> float:
    """사람 라벨 n개의 평균만으로 낸 95% 구간 폭."""
    import judge_scifact as js

    lab = np.random.default_rng(seed).permutation(len(truth))[:n]
    return 2 * js.Z_95 * float(np.sqrt(truth[lab].var(ddof=1) / n))


def check_label_count() -> None:
    """과제 3: 폭은 20->50->100에서 줄지만 150에서 BM25가 다시 넓어진다. 라벨만 쓰는 편이 더 좁다."""
    import judge_scifact as js

    exp = js.prepare()
    widths = {}
    for n in (20, 50, 100, 150):
        for r in js.system_rows(exp.judges, exp.systems, human_labels=n):
            if r["judge"] != "trained on weak+strong":
                continue
            truth = np.array([p.label for p in exp.systems[r["system"]]], dtype=float)
            ppi_w, lab_w = r["ppi_high"] - r["ppi_low"], label_only_width(truth, n, js.SEED)
            widths[(n, r["system"])] = (round(ppi_w, 3), round(lab_w, 3))
            print(f"과제 3: n={n:3d} {r['system']:16s} PPI 폭 {ppi_w:.3f}, 라벨만 {lab_w:.3f}")
    assert widths[(20, "BM25")][0] > widths[(50, "BM25")][0] > widths[(100, "BM25")][0]
    assert widths[(150, "BM25")][0] > widths[(100, "BM25")][0]
    assert all(p > lab for p, lab in widths.values())


if __name__ == "__main__":
    check_threshold()
    check_weights()
    check_label_count()
    print("모든 답이 맞다")
