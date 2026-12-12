"""SciFact dev에서 앞 단계가 고른 상위 n개를 cross-encoder로 다시 매기고, 03의 상한(oracle)과 비교한다.

앞 단계(후보를 고르는 쪽) 세 가지
- "BM25": 01의 BM25. BEIR 논문이 같은 reranker로 잰 BM25 + CE 값(SciFact nDCG@10 0.688)과 맞춰 볼 수 있다.
  https://arxiv.org/abs/2104.08663
- "bge-small cosine": 02의 dense 검색
- "min-max top alpha=0.7": 03에서 train 질문으로 고른 hybrid(results/hybrid_scifact.csv의 최고 행)

reranker
- cross-encoder/ms-marco-MiniLM-L6-v2 (Apache 2.0, 22.7M parameter, MS MARCO로 학습, CPU로 돈다):
  https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a
  출력은 logit 하나다. 확률로 바꾸지 않아도 순서는 같다(sigmoid는 단조 증가).
- [GPU 24GB] Qwen3-Reranker-0.6B는 gpu/qwen3_reranker.py가 같은 후보로 돌린다.

줄인 것
- 질문마다 두 앞 단계의 상위 100개를 합친 문서만 점수 낸다. 그 밖의 문서는 다시 매길 일이 없다.
- 점수는 `.data/cache/<이름>.json`에 {질문 id: {문서 id: 점수}}로 둔다. 처음 한 번 CPU로 몇 분 걸린다.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence

from encoders import cache_path
from eval_metrics import evaluate
from hybrid_scifact import CANDIDATES, DEPTH, Split, oracle_ndcg, to_run, weighted_run
from rerank import rerank_run
from scifact import Doc

CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L6-v2"
CROSS_ENCODER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
HYBRID_ALPHA = 0.7  # 03이 train 질문 809개로 고른 값(min-max "top")
BATCH_SIZE = 64  # CPU에서 메모리를 크게 쓰지 않는 크기
CUTOFFS = (("ndcg", 10), ("recall", 10), ("recall", 100))

Scores = dict[str, dict[str, float]]  # {질문 id: {문서 id: 점수}}


def base_runs(split: Split, docs: Sequence[Doc]) -> dict[str, dict[str, list[str]]]:
    """앞 단계 세 가지의 run. 질문마다 상위 DEPTH(100)개."""
    return {
        "BM25": to_run(split.bm25, docs, split.queries),
        "bge-small cosine": to_run(split.dense, docs, split.queries),
        f"min-max top alpha={HYBRID_ALPHA}": weighted_run(split, docs, HYBRID_ALPHA, "top"),
    }


def pairs_to_score(runs: Mapping[str, Mapping[str, Sequence[str]]]) -> dict[str, list[str]]:
    """질문마다 앞 단계들의 상위 DEPTH개를 합친 문서 id(처음 나온 순서). 이것만 reranker에 넣는다."""
    out: dict[str, list[str]] = {}
    for run in runs.values():
        for qid, ranked in run.items():
            seen = out.setdefault(qid, [])
            seen.extend(d for d in ranked[:DEPTH] if d not in seen)
    return out


def cached_scores(
    name: str,
    pairs: Mapping[str, Sequence[str]],
    score_fn: Callable[[list[tuple[str, str]]], list[float]],
    query_text: Mapping[str, str],
    doc_text: Mapping[str, str],
) -> Scores:
    """pairs의 점수를 캐시에서 읽고, 없는 짝만 score_fn으로 계산해 캐시에 더한다."""
    path = cache_path(name).with_suffix(".json")
    scores: Scores = json.loads(path.read_text()) if path.exists() else {}
    todo = [(q, d) for q, ds in pairs.items() for d in ds if d not in scores.get(q, {})]
    if todo:
        values = score_fn([(query_text[q], doc_text[d]) for q, d in todo])
        for (q, d), v in zip(todo, values, strict=True):
            scores.setdefault(q, {})[d] = float(v)
        path.write_text(json.dumps(scores))
    return scores


def minilm_score_fn() -> tuple[Callable[[list[tuple[str, str]]], list[float]], dict]:
    """MiniLM cross-encoder의 점수 함수와, 마지막 호출의 짝 수·걸린 초를 담는 dict."""
    from sentence_transformers import CrossEncoder  # 무거운 import는 쓸 때만

    model = CrossEncoder(CROSS_ENCODER, revision=CROSS_ENCODER_REVISION, device="cpu")
    timing: dict = {}

    def score(batch: list[tuple[str, str]]) -> list[float]:
        t0 = time.perf_counter()
        out = model.predict(batch, batch_size=BATCH_SIZE, show_progress_bar=False)
        timing.update(pairs=len(batch), seconds=time.perf_counter() - t0)
        return [float(x) for x in out]

    return score, timing


def depth_rows(
    runs: Mapping[str, Mapping[str, Sequence[str]]],
    scores: Scores,
    rel: dict[str, set[str]],
    reranker: str,
) -> list[dict]:
    """앞 단계마다 후보 n개(10, 20, 50, 100)를 다시 매긴 nDCG@10과, 같은 후보의 oracle 상한."""
    rows = []
    for base, run in runs.items():
        before = evaluate(run, rel, CUTOFFS)["ndcg@10"]
        for n in CANDIDATES:
            after = evaluate(rerank_run(run, scores, n), rel, CUTOFFS)
            rows.append(
                {
                    "base": base,
                    "reranker": reranker,
                    "candidates": n,
                    "base_ndcg@10": before,
                    "ndcg@10": after["ndcg@10"],
                    "recall@10": after["recall@10"],
                    "oracle_ndcg@10": oracle_ndcg(run, rel, n),
                }
            )
    return rows


def summary_rows(
    runs: Mapping[str, Mapping[str, Sequence[str]]],
    scores: Scores,
    rel: dict[str, set[str]],
    reranker: str = "MiniLM-L6",
    n: int = DEPTH,
) -> list[dict]:
    """트랙 비교표용: 앞 단계 그대로와, 상위 n개를 다시 매긴 것. 열은 method와 세 지표."""
    rows = []
    for base, run in runs.items():
        rows.append({"method": base, **evaluate(run, rel, CUTOFFS)})
        rows.append(
            {
                "method": f"{base} + {reranker} top{n}",
                **evaluate(rerank_run(run, scores, n), rel, CUTOFFS),
            }
        )
    return rows
