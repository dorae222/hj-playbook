"""lesson 01~07이 `results/`에 남긴 CSV를 모아 트랙 전체를 비교하는 표로 만든다(00-overview가 쓴다).

이 모듈은 다시 계산하지 않는다. 각 lesson의 `run.py`가 쓴 CSV만 읽는다. 그래서 데이터와 모델이
없어도 돌고, lesson의 숫자가 바뀌면 여기서도 같이 바뀐다.

비교의 바탕
- 검색 순위(01~04): SciFact dev 질문 300개, 초록 5,183개. 지표는 BEIR 채점 코드와 같은
  nDCG@10, recall@10, recall@100이다(shared/eval_metrics.py).
- prompt에 들어간 근거(05, 07): 근거 문장이 있는 dev 질문 188개. 같은 bge-small 문장 벡터로
  글자 예산을 채운 뒤 근거 문장 묶음이 통째로 들어간 비율(evidence_hit)을 센다.
- 평가(06): 같은 188개에서 1위 문장이 근거인지(Context Relevance)를 실제 값, judge, PPI 보정으로 본다.

줄인 것
- 04의 Qwen3-Reranker-0.6B 행은 24GB GPU 한 장에서 돌린 기록(04-reranker/logs/)을 CSV로 옮긴
  것이다. 다른 행은 CPU에서 냈다. 표의 `run` 열이 이를 가른다.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

TRACK_DIR = Path(__file__).resolve().parents[1]
RANK_METRICS = ("ndcg@10", "recall@10", "recall@100")
# 05와 07을 같은 조건에서 견주는 예산. 05의 "1500 chars" 행과 07의 budget 1500 행이 맞는다.
BUDGET = 1500
# 03에서 reranker 후보의 상한을 볼 때 쓰는 후보 수. 04의 "top100"과 같다.
CANDIDATES = 100


@dataclass(frozen=True)
class Lesson:
    """lesson 하나의 폴더와 실행 환경.

    folder: 트랙 안 폴더 이름(예: "01-bm25"). env: README 표의 실행 환경 표시.
    """

    folder: str
    topic: str
    env: str


LESSONS = (
    Lesson("01-bm25", "BM25가 세는 것", "[CPU]"),
    Lesson("02-dense-similarity", "dense embedding과 거리, 벡터 줄이기", "[CPU] + [GPU 24GB] 기록"),
    Lesson("03-hybrid-search", "RRF와 min-max 가중 합", "[CPU]"),
    Lesson("04-reranker", "cross-encoder reranker와 후보 수", "[CPU] + [GPU 24GB] 기록"),
    Lesson("05-chunking", "chunk 크기, 겹침, 제목, 글자 예산", "[CPU]"),
    Lesson("06-rag-evaluation", "ARES의 세 축, Self-RAG, judge와 PPI", "[CPU]"),
    Lesson("07-graphrag-raptor", "RAPTOR tree와 GraphRAG community", "[CPU]"),
)


def read(folder: str, name: str) -> pd.DataFrame:
    """`<folder>/results/<name>.csv`를 읽는다. 예: read("01-bm25", "bm25_scifact")."""
    return pd.read_csv(TRACK_DIR / folder / "results" / f"{name}.csv")


def result_files() -> pd.DataFrame:
    """lesson마다 results/ 안의 CSV 이름과 행 수. 열: lesson, file, rows."""
    rows = [
        (lesson.folder, path.name, len(pd.read_csv(path)))
        for lesson in LESSONS
        for path in sorted((TRACK_DIR / lesson.folder / "results").glob("*.csv"))
    ]
    return pd.DataFrame(rows, columns=["lesson", "file", "rows"])


# (lesson 폴더, CSV 이름, 실행 환경). 04의 Qwen3 행만 GPU 기록이다.
_RANK_SOURCES = (
    ("01-bm25", "bm25_scifact", "CPU"),
    ("02-dense-similarity", "dense_scifact", "CPU"),
    ("03-hybrid-search", "hybrid_scifact", "CPU"),
    ("04-reranker", "rerank_scifact", "CPU"),
    ("04-reranker", "qwen3_reranker_scifact", "GPU 기록"),
)
# 04는 03에서 train으로 고른 순위를 이름에서 "(train)"만 빼고 쓴다. 같은 순위라 이름을 맞춘다.
_SAME_METHOD = {"min-max top alpha=0.7": "min-max top alpha=0.7 (train)"}


def ranking_rows() -> pd.DataFrame:
    """01~04의 SciFact dev 순위 표를 모두 이어 붙인다(같은 method가 여러 lesson에 나온다).

    열: lesson, method, run, ndcg@10, recall@10, recall@100.
    """
    parts = []
    for folder, name, run in _RANK_SOURCES:
        df = read(folder, name)
        df["method"] = df["method"].replace(_SAME_METHOD)
        df.insert(0, "lesson", folder)
        df.insert(2, "run", run)
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def repeated_methods(rows: pd.DataFrame) -> pd.DataFrame:
    """여러 lesson에 나온 method마다 지표 값의 가짓수. 모두 1이면 lesson끼리 값이 같다.

    열: method, lessons(나온 lesson 수), ndcg@10, recall@10, recall@100(서로 다른 값의 수).
    """
    grouped = rows.groupby("method")
    out = grouped[list(RANK_METRICS)].nunique()
    out.insert(0, "lessons", grouped["lesson"].nunique())
    return out[out["lessons"] > 1].reset_index()


def ranking_table() -> pd.DataFrame:
    """method마다 한 행. 처음 나온 lesson을 남기고 nDCG@10 순으로 놓는다."""
    rows = ranking_rows().drop_duplicates("method", keep="first")
    return rows.sort_values("ndcg@10").reset_index(drop=True)


def reranker_ceiling() -> pd.DataFrame:
    """1단계 순위마다 후보 100개의 oracle 상한(03)과 두 reranker의 실제 nDCG@10(04).

    열: base, base_ndcg@10, MiniLM-L6, Qwen3-Reranker-0.6B, oracle_ndcg@10.
    불변식: 두 reranker 값은 모두 oracle_ndcg@10 이하다.
    """
    parts = [read("04-reranker", name) for name in ("rerank_depth", "qwen3_reranker_depth")]
    depth = pd.concat(parts, ignore_index=True)
    depth = depth[depth["candidates"] == CANDIDATES]
    wide = depth.pivot(index="base", columns="reranker", values="ndcg@10")
    first = depth.drop_duplicates("base").set_index("base")
    wide.insert(0, "base_ndcg@10", first["base_ndcg@10"])
    wide["oracle_ndcg@10"] = first["oracle_ndcg@10"]
    wide.columns.name = None
    return wide.sort_values("base_ndcg@10").reset_index()


def vector_size_rows() -> pd.DataFrame:
    """02의 벡터 줄이기 두 표를 잇고, 처음(float32 전체 차원) 값에 대한 nDCG@10 비율을 붙인다.

    열: model, method, bytes, ndcg@10, kept(0~1).
    """
    parts = []
    for model, name in (
        ("bge-small", "dense_compress"),
        ("Qwen3-Embedding", "qwen3_embedding_mrl"),
    ):
        df = read("02-dense-similarity", name)[["method", "bytes", "ndcg@10"]].copy()
        df["kept"] = (df["ndcg@10"] / df["ndcg@10"].iloc[0]).round(4)  # 첫 행이 float32 전체
        df.insert(0, "model", model)
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def evidence_rows(budget: int = BUDGET) -> pd.DataFrame:
    """같은 글자 예산에서 05의 chunk 방식과 07의 층 쌓기가 근거를 담은 비율.

    05는 bge-small, 제목 없음 행만 쓴다(07이 같은 bge-small 문장 벡터를 쓴다).
    열: lesson, index, evidence_hit, chars.
    불변식: 05의 sent1과 07의 "sentences only"는 같은 index라 evidence_hit이 같다.
    """
    chunk = read("05-chunking", "chunk_scifact")
    keep = (
        (chunk["retriever"] == "bge-small cosine")
        & (~chunk["title"])
        & (chunk["select"] == f"{budget} chars")
    )
    a = chunk[keep].rename(columns={"chunking": "index"})
    a.insert(0, "lesson", "05-chunking")
    tree = read("07-graphrag-raptor", "raptor_scifact")
    b = tree[tree["budget"] == budget].copy()
    b.insert(0, "lesson", "07-graphrag-raptor")
    cols = ["lesson", "index", "evidence_hit", "chars"]
    out = pd.concat([a[cols], b[cols]], ignore_index=True)
    out["chars"] = out["chars"].round(1)
    return out


def judge_rows() -> pd.DataFrame:
    """06의 Context Relevance: 실제 값, judge 값, PPI 보정 값과 95% 구간이 실제 값을 품는지.

    열: system, judge, true_cr, judge_cr, ppi_cr, ppi_low, ppi_high, covers.
    """
    df = read("06-rag-evaluation", "system_cr")
    df["covers"] = (df["ppi_low"] <= df["true_cr"]) & (df["true_cr"] <= df["ppi_high"])
    return df
