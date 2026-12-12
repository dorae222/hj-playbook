"""SciFact에서 BM25(01)와 bge-small cosine(02)을 RRF와 min-max 가중 합으로 합쳐 채점한다.

순서
1. train 질문(809개)으로 RRF의 k와 가중 합의 alpha를 고른다.
2. 고른 값으로 dev 질문(300개)을 채점한다. 01, 02 lesson의 숫자는 모두 dev다.
   dev에서 고르면 dev 점수가 부풀므로, 고르는 데이터와 채점하는 데이터를 나눈다.

줄인 것
- 두 검색기 모두 문서 5,183개 전체를 점수 낸다(exact). RRF는 각자의 상위 DEPTH개만 합친다.
- 가중 합의 min-max는 두 가지로 해 본다.
  "all": 문서 전체의 최솟값·최댓값으로 맞춘다. 실제 엔진에서는 할 수 없는 계산이다.
  "top": 각 검색기의 상위 DEPTH개 안에서 맞추고, 상위에 없는 문서는 그 검색기에서 0을 받는다.
  # 실제: Elasticsearch linear retriever의 minmax normalizer가 "top" 쪽에 가깝다.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from bm25_scifact import build_index, score_matrix
from encoders import BGE_QUERY_PREFIX, encode_cached, normalize, top_k
from eval_metrics import evaluate, ndcg_at_k
from hybrid import fuse_runs_rrf, minmax
from scifact import Doc, Query, load_corpus, load_queries, qrels

DEPTH = 100  # 검색기마다 남기는 후보 수이자 합친 목록의 길이. recall@100까지 센다.
ALPHAS = tuple(round(0.1 * i, 1) for i in range(11))  # 0.0, 0.1, ..., 1.0
RRF_KS = (1, 5, 10, 20, 60, 100)  # 1은 순위 0부터 세는 Qdrant 기본값(k = 2)과 같은 식
CANDIDATES = (10, 20, 50, 100)  # reranker에 넘길 후보 수
CUTOFF = 10  # nDCG@10


@dataclass
class Split:
    """한 split의 질문과 두 검색기 점수. 점수 행렬 shape는 (질문 수, 문서 수)."""

    name: str
    queries: list[Query]
    bm25: np.ndarray
    dense: np.ndarray

    @property
    def qrels(self) -> dict[str, set[str]]:
        return qrels(self.queries)


def load_split(name: str, docs: Sequence[Doc]) -> Split:
    """train 또는 dev 질문을 읽고 BM25 점수와 bge-small cosine 점수를 만든다.

    문서 벡터는 02와 같은 캐시를 쓰고, train 질문 벡터는 처음 한 번 CPU로 만든다(수십 초).
    """
    queries = load_queries(split=name)
    bm25 = score_matrix(build_index(docs), queries)
    d = encode_cached([x.text for x in docs], "bge-small-scifact-corpus")
    q = encode_cached(
        [x.text for x in queries], f"bge-small-scifact-{name}", prefix=BGE_QUERY_PREFIX
    )
    return Split(name, queries, bm25, normalize(q) @ normalize(d).T)


def load_all() -> tuple[list[Doc], Split, Split]:
    docs = load_corpus()
    return docs, load_split("train", docs), load_split("dev", docs)


def to_run(scores: np.ndarray, docs: Sequence[Doc], queries: Sequence[Query]) -> dict:
    """점수 행렬 -> 질문 id별 상위 DEPTH 문서 id."""
    ranked = top_k(scores, [d.doc_id for d in docs], DEPTH)
    return {q.query_id: r for q, r in zip(queries, ranked, strict=True)}


def rrf_run(split: Split, docs: Sequence[Doc], k: float) -> dict:
    """두 검색기의 상위 DEPTH개를 RRF로 합친 run."""
    runs = [to_run(s, docs, split.queries) for s in (split.bm25, split.dense)]
    return fuse_runs_rrf(runs, k=k, depth=DEPTH)


def top_minmax(scores: np.ndarray, depth: int = DEPTH) -> np.ndarray:
    """행마다 상위 depth개 안에서 min-max로 맞추고, 그 밖의 문서는 0. shape는 입력과 같다."""
    part = np.argpartition(-scores, depth - 1, axis=1)[:, :depth]
    kept = np.take_along_axis(scores, part, axis=1)
    out = np.zeros_like(scores)
    np.put_along_axis(out, part, minmax(kept, axis=1), axis=1)
    return out


def weighted_run(split: Split, docs: Sequence[Doc], alpha: float, norm: str = "all") -> dict:
    """alpha * dense + (1 - alpha) * bm25. norm은 "all"(문서 전체) 또는 "top"(상위 DEPTH개)."""
    scale = {"all": lambda s: minmax(s, axis=1), "top": top_minmax}[norm]
    mixed = alpha * scale(split.dense) + (1 - alpha) * scale(split.bm25)
    return to_run(mixed, docs, split.queries)


def sweep(split: Split, docs: Sequence[Doc]) -> list[dict]:
    """RRF의 k와 가중 합의 alpha(두 정규화)를 바꿔 가며 채점한 행들. 행 하나가 설정 하나다."""
    runs = [("rrf", k, rrf_run(split, docs, k)) for k in RRF_KS]
    for norm in ("all", "top"):
        runs += [(f"minmax-{norm}", a, weighted_run(split, docs, a, norm)) for a in ALPHAS]
    return [
        {"split": split.name, "fusion": fusion, "param": param, **evaluate(run, split.qrels)}
        for fusion, param, run in runs
    ]


def best_param(rows: Sequence[dict], fusion: str, split: str = "train") -> float:
    """split에서 nDCG@10이 가장 높은 param. 같으면 먼저 나온(작은) 값."""
    cands = [r for r in rows if r["fusion"] == fusion and r["split"] == split]
    return max(cands, key=lambda r: r["ndcg@10"])["param"]


def oracle_ndcg(run: dict, rel: dict[str, set[str]], n: int) -> float:
    """상위 n개를 정답이 앞으로 오게 다시 놓았을 때의 nDCG@10 평균. 완벽한 reranker의 상한이다."""
    total = 0.0
    for qid, ranked in run.items():
        head = sorted(ranked[:n], key=lambda d: d not in rel[qid])  # 정답(False)이 앞, stable
        total += ndcg_at_k(head + ranked[n:], rel[qid], CUTOFF)
    return total / len(run)


def ceiling_rows(runs: dict[str, dict], rel: dict[str, set[str]]) -> list[dict]:
    """방식마다 후보 n개의 recall@n과, 그 후보를 완벽하게 다시 놓았을 때의 nDCG@10."""
    rows = []
    for method, run in runs.items():
        for n in CANDIDATES:
            recall = evaluate(run, rel, (("recall", n),))[f"recall@{n}"]
            oracle = oracle_ndcg(run, rel, n)
            rows.append(
                {"method": method, "candidates": n, "recall": recall, "oracle_ndcg@10": oracle}
            )
    return rows


def miss_counts(split: Split, docs: Sequence[Doc], depth: int = DEPTH) -> dict[str, int]:
    """상위 depth개에 정답이 하나도 없는 질문 수: BM25에서, dense에서, 둘 다에서."""
    runs = [to_run(s, docs, split.queries) for s in (split.bm25, split.dense)]
    miss = [{q for q, r in run.items() if not set(r[:depth]) & split.qrels[q]} for run in runs]
    return {"bm25": len(miss[0]), "dense": len(miss[1]), "both": len(miss[0] & miss[1])}
