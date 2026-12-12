"""SciFact 초록에 RAPTOR식 층을 더해, 위층 노드가 세부 질문의 근거를 prompt에 넣는 데 도움이 되는지 잰다.

RAPTOR(Sarthi et al., 2024, https://arxiv.org/abs/2401.18059, 코드 https://github.com/parthsarthi03/raptor)의
collapsed tree를 05-chunking의 글자 예산 실험 위에 옮긴 것이다.

층
- 문장(leaf): 초록을 문장 하나씩 자른 45,952개. 벡터는 05·06과 같은 bge-small 캐시다.
- 묶음(cluster): 초록마다 문장 벡터를 Gaussian Mixture로 묶는다. 묶음 수는 문장 3개에 하나꼴이다.
  묶음 노드의 글은 묶인 문장을 순서대로 이어 붙인 것이고, 벡터는 문장 벡터 평균의 방향이다.
- 문서(doc): 제목을 붙인 초록 전체. 벡터는 그 초록의 묶음 벡터 평균의 방향이다.

index 넷: 문장만(05의 sent1과 같다), 묶음만, 문장+묶음, 문장+묶음+문서. 한 index 안에서 모든 층을
함께 cosine으로 순위를 매긴다(collapsed tree). 순위대로 05의 paste_budget으로 750/1,500/3,000자까지 붙이고,
근거 묶음 하나가 다 들어갔는지(evidence_hit) 센다.

줄인 것
- # 실제: RAPTOR는 묶은 글을 LLM(gpt-3.5-turbo)으로 요약해 새 글을 만들고 그 요약을 다시 embedding한다.
  여기서는 LLM을 부르지 않고 묶인 문장을 그대로 잇는다. 그래서 위층 노드는 아래층보다 길기만 하고 짧게
  간추린 정보가 없다. 이 실험은 "묶기만 한 노드"가 예산을 어떻게 쓰는지까지만 보인다.
- # 실제: RAPTOR는 UMAP으로 차원을 줄인 뒤 BIC로 묶음 수를 고르고, 전체 문서에서 먼저 크게 묶은 다음
  묶음 안에서 다시 묶는다. 여기서는 초록 하나 안에서만, 묶음 수를 고정 비율로 정해 한 번 묶는다.
- paste_budget은 이미 붙은 문장이 다시 나와도 chunk 글 전체를 센다. 위층 노드가 아래층과 문장을 나누므로
  같은 문장이 두 번 예산을 먹을 수 있다. RAPTOR 코드도 고른 노드의 글을 그대로 잇는다.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from chunking import Chunk, evidence_hit, paste_budget, stable_order
from scifact import Doc, Query
from sklearn.mixture import GaussianMixture

SENTS_PER_CLUSTER = 3  # 이 lesson이 정한 값. 초록 평균 8.9문장이 묶음 3개 남짓이 된다
GMM_SEED = 0  # raptor_toy와 같다
GMM_REG_COVAR = 1e-3  # 같은 문장이 두 번 나온 초록에서도 분산이 0이 되지 않게
DISTINCT_DECIMALS = 3  # 벡터를 이 자리까지 같으면 같은 문장으로 본다. 공백만 다른 문장도 잡는다
BUDGETS = (750, 1_500, 3_000)  # 05-chunking과 같은 글자 예산
BUDGET = 1_500  # 여러 문장 근거 부분집합을 보는 예산
DEPTH = 200  # 질문마다 보는 상위 노드 수. 3,000자를 채우기에 넉넉하다
INDEXES = ("sentences only", "clusters only", "sentences+clusters", "sentences+clusters+docs")


def unit(v: np.ndarray) -> np.ndarray:
    """벡터 하나 (384,)의 길이를 1로 맞춘다. 평균 벡터의 방향만 쓴다(raptor_toy와 같다)."""
    return v / np.linalg.norm(v)


@dataclass(frozen=True)
class Index:
    """검색할 노드 목록과 벡터. vectors shape (len(chunks), 384), 행마다 정규화."""

    name: str
    chunks: list[Chunk]
    vectors: np.ndarray


def n_clusters(x: np.ndarray) -> int:
    """문장 n개 초록의 묶음 수: ceil(n / 3). 서로 다른 벡터 수보다 많게 두지 않는다.

    같은 문장이 반복된 초록에서 GMM이 빈 묶음을 만들며 경고를 내는 것을 막는다.
    예: 문장 9개 -> 3, 문장 1개 -> 1.
    """
    distinct = len(np.unique(np.round(x, DISTINCT_DECIMALS), axis=0))
    return max(1, min(math.ceil(len(x) / SENTS_PER_CLUSTER), distinct))


def cluster_labels(x: np.ndarray) -> np.ndarray:
    """문장 벡터 x (n, 384)의 묶음 번호 (n,). 묶음이 하나면 GMM을 돌리지 않는다."""
    k = n_clusters(x)
    if k == 1:
        return np.zeros(len(x), dtype=int)
    gmm = GaussianMixture(
        k, covariance_type="spherical", random_state=GMM_SEED, reg_covar=GMM_REG_COVAR
    )
    return gmm.fit(x).predict(x)


def doc_nodes(doc: Doc, s_vecs: np.ndarray) -> tuple[list[Chunk], list[np.ndarray]]:
    """초록 하나의 묶음 노드와 벡터. s_vecs는 그 초록의 문장 벡터 (문장 수, 384).

    묶음 순서는 그 묶음의 첫 문장 순서다. 노드의 sent_ids는 오름차순이라 Chunk 불변식을 지킨다.
    """
    labels = cluster_labels(s_vecs)
    chunks, vecs = [], []
    for g in dict.fromkeys(labels.tolist()):  # 처음 나온 순서
        ids = tuple(int(i) for i in np.flatnonzero(labels == g))
        chunks.append(Chunk(doc.doc_id, ids, "", tuple(doc.sentences[i] for i in ids)))
        vecs.append(unit(s_vecs[list(ids)].mean(axis=0)))
    return chunks, vecs


@dataclass(frozen=True)
class Tree:
    """세 층의 노드와 벡터."""

    leaves: list[Chunk]
    leaf_vecs: np.ndarray  # (45,952, 384)
    clusters: list[Chunk]
    cluster_vecs: np.ndarray  # (묶음 수, 384)
    docs: list[Chunk]
    doc_vecs: np.ndarray  # (5,183, 384)


def build_tree(docs: Sequence[Doc], leaves: Sequence[Chunk], leaf_vecs: np.ndarray) -> Tree:
    """문장 노드(06의 Sentences 순서: 초록 순서, 문장 순서) 위에 묶음과 문서 층을 만든다."""
    start = 0
    clusters, c_vecs, doc_chunks, d_vecs = [], [], [], []
    for d in docs:
        n = len(d.sentences)
        cs, vs = doc_nodes(d, leaf_vecs[start : start + n])
        start += n
        clusters += cs
        c_vecs += vs
        doc_chunks.append(Chunk(d.doc_id, tuple(range(n)), d.title, d.sentences))
        d_vecs.append(unit(np.mean(vs, axis=0)))
    assert start == len(leaves), "문장 노드가 초록 순서와 맞지 않는다"
    return Tree(list(leaves), leaf_vecs, clusters, np.array(c_vecs), doc_chunks, np.array(d_vecs))


def indexes(t: Tree) -> list[Index]:
    """INDEXES 순서의 index 넷."""
    layers = {
        "sentences": (t.leaves, t.leaf_vecs),
        "clusters": (t.clusters, t.cluster_vecs),
        "docs": (t.docs, t.doc_vecs),
    }
    out = []
    for name in INDEXES:
        parts = [layers[p] for p in name.removesuffix(" only").split("+")]
        out.append(Index(name, [c for p in parts for c in p[0]], np.vstack([p[1] for p in parts])))
    return out


def multi_sentence(q: Query) -> bool:
    """근거 묶음 가운데 문장이 둘 이상인 것이 있으면 True. dev 188개 가운데 24개."""
    return any(len(g) > 1 for groups in q.evidence.values() for g in groups)


def score_index(index: Index, queries: Sequence[Query], q_vecs: np.ndarray, budget: int) -> dict:
    """질문마다 예산까지 붙이고 평균을 낸다.

    evidence_hit: 근거 묶음 하나가 다 들어간 질문 비율.
    upper_share: 붙은 노드 가운데 문장이 둘 이상인 노드(묶음·문서)의 비율. Table 18의 요약 노드 비율과 같은 뜻.
    chars: 붙은 글자 수 평균.
    """
    hits, shares, chars = [], [], []
    for q, v in zip(queries, q_vecs, strict=True):
        order = stable_order(index.vectors @ v, DEPTH)
        p = paste_budget(index.chunks, order, budget)
        hits.append(evidence_hit(p.sentences, q.evidence))
        upper = [len(index.chunks[i].sent_ids) > 1 for i in order[: p.n_chunks]]
        shares.append(float(np.mean(upper)) if upper else 0.0)
        chars.append(p.chars)
    return {
        "evidence_hit": float(np.mean(hits)),
        "upper_share": float(np.mean(shares)),
        "chars": float(np.mean(chars)),
    }


def budget_rows(idx: Sequence[Index], queries: Sequence[Query], q_vecs: np.ndarray) -> list[dict]:
    """index x 예산마다 score_index 한 행."""
    return [
        {"index": ix.name, "budget": b, "claims": len(queries)}
        | score_index(ix, queries, q_vecs, b)
        for ix in idx
        for b in BUDGETS
    ]


def subset_rows(idx: Sequence[Index], queries: Sequence[Query], q_vecs: np.ndarray) -> list[dict]:
    """예산 1,500자에서 여러 문장 근거가 있는 claim과 그 밖의 claim을 나눠 잰다."""
    multi = np.array([multi_sentence(q) for q in queries])
    rows = []
    for name, mask in (("multi-sentence evidence", multi), ("single-sentence evidence", ~multi)):
        qs = [q for q, m in zip(queries, mask, strict=True) if m]
        for ix in idx:
            s = score_index(ix, qs, q_vecs[mask], BUDGET)
            rows.append({"subset": name, "claims": len(qs), "index": ix.name} | s)
    return rows


def prepare() -> tuple[list[Index], list[Query], np.ndarray, Tree]:
    """SciFact를 읽고 index 넷과 dev claim(근거 있는 188개)과 그 벡터를 만든다."""
    from judge_scifact import Sentences, query_vectors
    from scifact import load_corpus, load_queries

    docs = load_corpus()
    sents = Sentences.from_docs(docs)
    tree = build_tree(docs, sents.chunks, sents.vectors())
    dev_all = load_queries(split="dev")
    keep = [i for i, q in enumerate(dev_all) if q.evidence]
    q_vecs = query_vectors(dev_all, "dev")[keep]
    return indexes(tree), [dev_all[i] for i in keep], q_vecs, tree
