"""SciFact에서 Context Relevance judge를 학습해, weak/strong negative가 judge를 어떻게 바꾸는지 잰다.

ARES(https://arxiv.org/abs/2311.09476) 3절의 judge 학습과 PPI 보정을 문장 단위 검색에 옮긴 것이다.

데이터
- 짝(claim, 문장)의 라벨은 SciFact의 근거 문장(evidence)으로 정한다(Wadden et al., 2020,
  https://arxiv.org/abs/2004.14974). train claim으로 학습하고 dev claim 188개로 잰다.
- positive: 근거 문장. strong negative: 같은 정답 초록의 근거가 아닌 문장.
  weak negative: 정답이 아닌 초록에서 아무렇게나 뽑은 문장. positive 하나마다 strong 1개, weak 2개.

judge 셋
- word overlap: 불용어를 뺀 단어가 하나라도 겹치면 관련 있음(ARES 글의 단어 겹침 judge).
- trained on weak: positive + weak 2개로 학습한 logistic regression.
- trained on weak+strong: positive + weak 1개 + strong 1개로 학습. negative 수는 위와 같다.
  입력은 bge-small 벡터(02와 같은 캐시)로 만든 [q * s, |q - s|] (768,)이다.

줄인 것
- # 실제: ARES judge는 DeBERTa-v3-Large를 (질문, chunk) 이어 붙인 입력으로 fine-tune한다.
  여기서는 벡터를 고정하고 그 위에 선형 분류기만 학습한다. CPU로 몇 초다.
- # 실제: ARES는 질문을 LLM으로 만들고, negative도 그 질문에 맞춰 뽑는다. SciFact는 claim이 이미 있다.
- 같은 초록의 근거가 아닌 문장도 claim과 어느 정도 관련 있을 수 있다. 라벨은 데이터가 정한 근거만 1로 둔다.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from bm25 import BM25Index, tokenize
from chunking import Chunk, ChunkSpec, chunk_doc, stable_order
from encoders import BGE_QUERY_PREFIX, encode_cached, normalize
from scifact import Doc, Query
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression

SEED = 0  # weak negative 뽑기와 사람 라벨을 달 claim 고르기
WEAK_PER_POSITIVE = 2  # positive 하나마다 weak negative 수. 두 judge의 negative 수를 같게 맞춘다
HUMAN_LABELS = 50  # PPI에서 사람이 라벨을 단다고 보는 dev claim 수(이 lesson이 정한 값)
Z_95 = 1.96  # 95% 정규 근사 구간
MAX_ITER = 2_000  # logistic regression이 수렴하도록 넉넉히
JUDGES = ("word overlap", "trained on weak", "trained on weak+strong")
TRAIN_KINDS = {
    "trained on weak": {("weak", 0), ("weak", 1)},
    "trained on weak+strong": {("weak", 0), ("strong", 0)},
}  # (종류, slot): 두 judge 모두 positive 하나에 negative 둘


@dataclass(frozen=True)
class Pair:
    """judge 짝 하나. query: claim 번호, sent: 문장 번호(sentences 안), slot: 같은 종류 안의 몇 번째."""

    query: int
    sent: int
    label: int
    kind: str  # positive, strong, weak
    slot: int = 0


@dataclass(frozen=True)
class Sentences:
    """초록을 문장 하나씩 자른 목록과 (문서 id, 문장 번호) -> 목록 번호."""

    chunks: list[Chunk]
    index: dict[tuple[str, int], int]

    @classmethod
    def from_docs(cls, docs: Sequence[Doc]) -> Sentences:
        chunks = [c for d in docs for c in chunk_doc(d.doc_id, d.title, d.sentences, ChunkSpec(1))]
        return cls(chunks, {(c.doc_id, c.sent_ids[0]): i for i, c in enumerate(chunks)})

    def vectors(self) -> np.ndarray:
        """bge-small 문장 벡터 (45,952, 384), 정규화. 05-chunking의 sent1 캐시와 같다."""
        return normalize(encode_cached([c.text for c in self.chunks], "bge-small-chunks-sent1"))


def evidence_sentences(q: Query) -> set[tuple[str, int]]:
    """claim의 근거 문장 (문서 id, 문장 번호) 집합."""
    return {(d, s) for d, groups in q.evidence.items() for g in groups for s in g}


def _weak(q: Query, sents: Sentences, rng: np.random.Generator) -> int:
    """정답 초록이 아닌 곳에서 아무 문장 하나."""
    while True:
        j = int(rng.integers(len(sents.chunks)))
        if sents.chunks[j].doc_id not in q.relevant:
            return j


def make_pairs(
    queries: Sequence[Query], docs: Sequence[Doc], sents: Sentences, seed: int = SEED
) -> list[Pair]:
    """근거 문장마다 positive 1, strong 1(같은 초록에 근거 아닌 문장이 있을 때), weak 2.

    불변식: positive 수 == weak 수 / WEAK_PER_POSITIVE, strong 수 <= positive 수
    """
    rng = np.random.default_rng(seed)
    n_sent = {d.doc_id: len(d.sentences) for d in docs}
    pairs = []
    for qi, q in enumerate(queries):
        ev = evidence_sentences(q)
        for doc_id, s in sorted(ev):
            pairs.append(Pair(qi, sents.index[(doc_id, s)], 1, "positive"))
            others = [t for t in range(n_sent[doc_id]) if (doc_id, t) not in ev]
            if others:
                j = sents.index[(doc_id, int(rng.choice(others)))]
                pairs.append(Pair(qi, j, 0, "strong"))
            for slot in range(WEAK_PER_POSITIVE):
                pairs.append(Pair(qi, _weak(q, sents, rng), 0, "weak", slot))
    return pairs


def features(q_vecs: np.ndarray, s_vecs: np.ndarray, pairs: Sequence[Pair]) -> np.ndarray:
    """[q * s, |q - s|] (짝 수, 768). 두 벡터 모두 정규화한 bge-small 벡터."""
    q = q_vecs[[p.query for p in pairs]]  # (n, 384)
    s = s_vecs[[p.sent for p in pairs]]  # (n, 384)
    return np.hstack([q * s, np.abs(q - s)])


def query_vectors(queries: Sequence[Query], split: str) -> np.ndarray:
    """claim 벡터 (질문 수, 384), 정규화. 03과 같은 캐시 이름이라 질문 전체를 넣어야 한다."""
    return normalize(
        encode_cached([q.text for q in queries], f"bge-small-scifact-{split}", BGE_QUERY_PREFIX)
    )


def train_judge(
    q_vecs: np.ndarray, s_vecs: np.ndarray, pairs: Sequence[Pair], judge: str
) -> LogisticRegression:
    """positive와 TRAIN_KINDS[judge]의 negative로 logistic regression을 학습한다."""
    keep = [p for p in pairs if p.kind == "positive" or (p.kind, p.slot) in TRAIN_KINDS[judge]]
    x = features(q_vecs, s_vecs, keep)
    return LogisticRegression(max_iter=MAX_ITER).fit(x, [p.label for p in keep])


def _content_words(text: str) -> set[str]:
    return set(tokenize(text)) - ENGLISH_STOP_WORDS


def overlap_predict(
    queries: Sequence[Query], sents: Sentences, pairs: Sequence[Pair]
) -> np.ndarray:
    """불용어를 뺀 단어가 하나라도 겹치면 1. (짝 수,) int."""
    return np.array(
        [
            int(
                bool(
                    _content_words(queries[p.query].text)
                    & _content_words(sents.chunks[p.sent].text)
                )
            )
            for p in pairs
        ]
    )


@dataclass
class Judges:
    """세 judge를 한 곳에. predict(judge, 짝)는 0/1 (짝 수,)."""

    queries: Sequence[Query]
    q_vecs: np.ndarray
    sents: Sentences
    s_vecs: np.ndarray
    models: dict[str, LogisticRegression]

    def predict(self, judge: str, pairs: Sequence[Pair]) -> np.ndarray:
        if judge == "word overlap":
            return overlap_predict(self.queries, self.sents, pairs)
        return self.models[judge].predict(features(self.q_vecs, self.s_vecs, pairs))


def accuracy_rows(judges: Judges, pairs: Sequence[Pair]) -> list[dict]:
    """judge x 짝 종류마다 맞힌 비율. positive는 1, negative는 0이 맞는 답이다."""
    rows = []
    for judge in JUDGES:
        for kind in ("positive", "weak", "strong"):
            part = [p for p in pairs if p.kind == kind]
            pred = judges.predict(judge, part)
            acc = float(np.mean(pred == np.array([p.label for p in part])))
            rows.append({"judge": judge, "kind": kind, "pairs": len(part), "accuracy": acc})
    return rows


def top1_pairs(
    queries: Sequence[Query], sents: Sentences, s_vecs: np.ndarray, q_vecs: np.ndarray
) -> dict[str, list[Pair]]:
    """두 검색 시스템이 claim마다 1위로 가져온 문장. label은 그 문장이 근거 문장인가."""
    index = BM25Index([tokenize(c.text) for c in sents.chunks])
    top = {
        "BM25": [int(stable_order(index.scores(tokenize(q.text)), 1)[0]) for q in queries],
        "bge-small cosine": [int(stable_order(s_vecs @ v, 1)[0]) for v in q_vecs],
    }
    out = {}
    for system, picks in top.items():
        out[system] = []
        for qi, (q, j) in enumerate(zip(queries, picks, strict=True)):
            c = sents.chunks[j]
            hit = int((c.doc_id, c.sent_ids[0]) in evidence_sentences(q))
            out[system].append(Pair(qi, j, hit, "top1"))
    return out


@dataclass(frozen=True)
class Estimate:
    """시스템 점수 추정값과 95% 구간."""

    value: float
    low: float
    high: float


def ppi(judge_all: np.ndarray, labeled: np.ndarray, truth: np.ndarray) -> Estimate:
    """PPI(prediction-powered inference) 평균 추정. ARES 3.3절.

    judge_all: judge의 0/1 (N,), labeled: 사람이 라벨을 단 위치 (n,), truth: 그 위치의 사람 라벨 (n,).
    추정 = 라벨 없는 곳의 judge 평균 - 라벨 단 곳에서 judge가 틀린 평균(judge - 사람).
    예: judge가 늘 1이고 사람 라벨이 반만 1이면 1 - 0.5 = 0.5.
    """
    rest = np.setdiff1d(np.arange(len(judge_all)), labeled)
    rect = judge_all[labeled].astype(float) - truth  # (n,) judge가 사람보다 얼마나 후한가
    value = float(judge_all[rest].mean() - rect.mean())
    var = judge_all[rest].var(ddof=1) / len(rest) + rect.var(ddof=1) / len(rect)
    half = Z_95 * float(np.sqrt(var))
    return Estimate(value, value - half, value + half)


def system_rows(
    judges: Judges,
    systems: dict[str, list[Pair]],
    seed: int = SEED,
    human_labels: int = HUMAN_LABELS,
) -> list[dict]:
    """시스템 x judge마다 실제 Context Relevance, judge 평균, PPI 보정값과 구간.

    사람 라벨을 다는 claim(human_labels개)은 seed로 한 번 골라 모든 시스템과 judge에 같이 쓴다.
    """
    n = len(next(iter(systems.values())))
    labeled = np.sort(np.random.default_rng(seed).permutation(n)[:human_labels])
    rows = []
    for system, pairs in systems.items():
        truth = np.array([p.label for p in pairs], dtype=float)
        for judge in JUDGES:
            pred = judges.predict(judge, pairs)
            est = ppi(pred, labeled, truth[labeled])
            rows.append(
                {"system": system, "judge": judge, "true_cr": float(truth.mean())}
                | {"judge_cr": float(pred.mean()), "ppi_cr": est.value}
                | {"ppi_low": est.low, "ppi_high": est.high}
            )
    return rows


@dataclass
class Experiment:
    """run.py, 노트북, 과제 답이 같이 쓰는 준비물: 학습한 judge, dev 짝, 두 시스템의 1위 문장."""

    judges: Judges
    dev_pairs: list[Pair]
    systems: dict[str, list[Pair]]


def prepare() -> Experiment:
    """SciFact를 읽고 train claim으로 judge 둘을 학습한 뒤 dev(근거 있는 188개)를 준비한다."""
    from scifact import load_corpus, load_queries

    docs = load_corpus()
    sents = Sentences.from_docs(docs)
    s_vecs = sents.vectors()
    train = load_queries(split="train")
    train_pairs = make_pairs(train, docs, sents)
    tq = query_vectors(train, "train")
    models = {j: train_judge(tq, s_vecs, train_pairs, j) for j in TRAIN_KINDS}

    dev_all = load_queries(split="dev")
    dq_all = query_vectors(dev_all, "dev")
    keep = [i for i, q in enumerate(dev_all) if q.evidence]
    dev, dq = [dev_all[i] for i in keep], dq_all[keep]
    judges = Judges(dev, dq, sents, s_vecs, models)
    return Experiment(judges, make_pairs(dev, docs, sents), top1_pairs(dev, sents, s_vecs, dq))
