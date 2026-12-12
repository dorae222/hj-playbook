"""두 논문의 표를 data/*.json에서 읽어 글이 쓰는 평균과 차이를 다시 계산한다.

- data/ares_table1.json: ARES(https://arxiv.org/abs/2311.09476 v2) Table 1의 정확도 행.
  가짜 RAG 시스템의 출력 하나하나를 judge가 맞게 채점한 비율(%)이다.
- data/selfrag_ablation.json: Self-RAG(https://arxiv.org/abs/2310.11511 v1) Figure 3(a).
  7B 모델(학습 데이터 5만 개)에서 추론 방식만 바꾼 정확도(%).
"""

from __future__ import annotations

import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def load(name: str) -> dict:
    """data/<name>.json을 읽는다."""
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def ares_means(axis: str = "context_relevance") -> dict[str, float]:
    """방법마다 데이터셋 6개의 평균 정확도. axis는 context_relevance 또는 answer_relevance.

    예: ares_means()["ARES"] - ares_means()["RAGAS"] -> 59.92(%p)
    """
    table = load("ares_table1")[axis]
    return {method: sum(v) / len(v) for method, v in table.items()}


def ares_rows() -> list[dict]:
    """축 x 데이터셋마다 세 방법의 정확도를 한 행에."""
    t = load("ares_table1")
    rows = []
    for axis in ("context_relevance", "answer_relevance"):
        for i, name in enumerate(t["datasets"]):
            rows.append({"axis": axis, "dataset": name} | {m: v[i] for m, v in t[axis].items()})
    return rows


def selfrag_rows() -> list[dict]:
    """추론 방식마다 PopQA와 PubHealth 정확도."""
    t = load("selfrag_ablation")
    return [
        {"inference": name} | dict(zip(t["tasks"], v, strict=True))
        for name, v in t["accuracy"].items()
    ]
