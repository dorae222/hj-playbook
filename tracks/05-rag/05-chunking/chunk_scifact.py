"""SciFact에서 chunk 크기, 겹침, 제목 붙이기를 바꿔 근거 문장이 prompt에 들어가는지 센다.

데이터와 정답
- SciFact dev claim 300개 가운데 근거 문장(evidence)이 있는 188개. 근거 묶음은 claim을 판단하는 데 필요한
  문장들이다(Wadden et al., 2020, https://arxiv.org/abs/2004.14974).
- 초록 5,183개, 문장 45,952개(평균 8.9문장, 문장 평균 157자). 문장 경계는 데이터가 나눠 둔 것이다.

고르는 방법 두 가지
- top-5: 점수 상위 chunk 5개를 붙인다. 5는 facebook/rag-sequence-nq config의 n_docs다.
- 글자 예산: 상위부터 예산까지 붙인다. 기준 1,500자는 제목을 붙인 초록 한 편의 평균 길이(1,502자)에 맞췄고,
  750자와 3,000자도 잰다.

검색기
- BM25: 01-bm25의 BM25Index(k1 1.2, b 0.75)로 chunk마다 점수를 낸다.
- bge-small cosine: 02와 같은 모델과 질문 instruction. chunk 벡터는 `.data/cache/`에 둔다.

줄인 것
- 질문마다 상위 100개 chunk만 본다(1,500자를 채우는 데 문장 chunk 10개 남짓이면 된다).
- 붙인 글을 LLM에 넣어 답을 만들지는 않는다. 답이 적힌 문장이 prompt에 들어갔는지까지만 센다.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from bm25 import BM25Index, tokenize
from chunking import (
    Chunk,
    ChunkSpec,
    Pasted,
    chunk_doc,
    evidence_hit,
    evidence_recall,
    paste_budget,
    paste_top_k,
    stable_order,
)
from encoders import BGE_QUERY_PREFIX, encode_cached, normalize
from scifact import Doc, Query, load_queries

TOP_K = 5  # facebook/rag-sequence-nq config의 n_docs
BUDGET = 1_500  # 글자. 제목 붙인 초록 한 편의 평균 1,502자(초록 1,404 + 제목 97)
BUDGETS = (750, BUDGET, 3_000)  # 예산을 반, 그대로, 두 배로 바꿔 본다
DEPTH = 100  # 질문마다 보는 상위 chunk 수
SPECS = (
    ChunkSpec(1),
    ChunkSpec(1, title=True),
    ChunkSpec(2),
    ChunkSpec(2, title=True),
    ChunkSpec(3),
    ChunkSpec(3, title=True),
    ChunkSpec(2, overlap=1),
    ChunkSpec(2, overlap=1, title=True),
    ChunkSpec(None),
)
RETRIEVERS = ("BM25", "bge-small cosine")


def chunk_corpus(docs: Sequence[Doc], spec: ChunkSpec) -> list[Chunk]:
    """모든 초록을 spec대로 자른다. chunk 순서는 문서 순서, 문서 안에서는 문장 순서."""
    return [c for d in docs for c in chunk_doc(d.doc_id, d.title, d.sentences, spec)]


def cache_name(spec: ChunkSpec) -> str:
    """chunk 벡터 캐시 이름. 예: bge-small-chunks-sent2-overlap1-title."""
    return f"bge-small-chunks-{spec.name}" + ("-title" if spec.title else "")


def bm25_orders(chunks: Sequence[Chunk], queries: Sequence[Query]) -> list[np.ndarray]:
    """질문마다 BM25 점수 상위 DEPTH개 chunk 번호(1위부터)."""
    index = BM25Index([tokenize(c.text) for c in chunks])
    return [stable_order(index.scores(tokenize(q.text)), DEPTH) for q in queries]


def dense_orders(
    chunks: Sequence[Chunk], queries: Sequence[Query], spec: ChunkSpec
) -> list[np.ndarray]:
    """질문마다 bge-small cosine 상위 DEPTH개 chunk 번호. 처음엔 chunk를 벡터로 바꾸느라 몇 분 걸린다."""
    d = normalize(encode_cached([c.text for c in chunks], cache_name(spec)))  # (chunk 수, 384)
    dev = load_queries(split="dev")  # 02의 캐시(질문 300개)를 그대로 쓰려고 전체를 넣는다
    q = encode_cached([x.text for x in dev], "bge-small-scifact-dev", prefix=BGE_QUERY_PREFIX)
    by_id = dict(zip([x.query_id for x in dev], normalize(q), strict=True))
    return [stable_order(d @ by_id[x.query_id], DEPTH) for x in queries]


def score_pasted(queries: Sequence[Query], pasted: Sequence[Pasted]) -> dict[str, float]:
    """질문 평균: 근거 묶음이 통째로 들어간 비율, 근거 문장 recall, 붙은 글자 수, 붙은 chunk 수."""
    pairs = list(zip(queries, pasted, strict=True))
    return {
        "evidence_hit": float(np.mean([evidence_hit(p.sentences, q.evidence) for q, p in pairs])),
        "evidence_recall": float(
            np.mean([evidence_recall(p.sentences, q.evidence) for q, p in pairs])
        ),
        "chars": float(np.mean([p.chars for p in pasted])),
        "chunks_pasted": float(np.mean([p.n_chunks for p in pasted])),
    }


def spec_rows(
    docs: Sequence[Doc],
    queries: Sequence[Query],
    spec: ChunkSpec,
    budgets: Sequence[int] = BUDGETS,
    retrievers: Sequence[str] = RETRIEVERS,
) -> list[dict]:
    """spec 하나로 자르고, 검색기마다 top-5와 글자 예산으로 붙인 결과 행."""
    chunks = chunk_corpus(docs, spec)
    finders: dict[str, Callable[[], list[np.ndarray]]] = {
        "BM25": lambda: bm25_orders(chunks, queries),
        "bge-small cosine": lambda: dense_orders(chunks, queries, spec),
    }
    rows = []
    for name in retrievers:
        orders = finders[name]()
        picks = {f"top{TOP_K}": [paste_top_k(chunks, o, TOP_K) for o in orders]}
        picks |= {f"{b} chars": [paste_budget(chunks, o, b) for o in orders] for b in budgets}
        for select, pasted in picks.items():
            head = {"chunking": spec.name, "title": spec.title or spec.size is None}
            head |= {"retriever": name, "select": select, "index_chunks": len(chunks)}
            rows.append(head | score_pasted(queries, pasted))
    return rows


def evidence_queries(queries: Sequence[Query]) -> list[Query]:
    """근거 문장이 있는 질문만. dev에서는 188개."""
    return [q for q in queries if q.evidence]
