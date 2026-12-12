"""두 글의 예제: 문서 세 개로 RAG의 p(y|x)를 계산하고, 여섯 문장 규정을 잘라 prompt에 붙인다.

- RAG 글: 질문 벡터, 문서 벡터, generator 확률은 손으로 정한 값이다(학습한 값이 아니다).
  식은 RAG-Sequence(Lewis et al., 2020, https://arxiv.org/abs/2005.11401 식 1)를 따른다.
- chunking 글: embedding 모델 대신 질문 단어가 chunk에 나오는 횟수의 합을 점수로 쓴다.
  # 실제: RAG의 retriever는 DPR 벡터의 내적, 요즘 RAG는 embedding cosine이나 BM25를 쓴다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from chunking import ChunkSpec, Pasted, chunk_doc, paste_top_k, stable_order

# ---- RAG 글: 문서 세 개 --------------------------------------------------------------------
RAG_QUERY = "재택근무는 주 며칠까지 되나요"
RAG_Q = np.array([1, 1, 0])  # (3,) 손으로 따라가기 쉽게 정한 정수
OLD_Z1 = "재택근무는 주 2일까지 신청할 수 있다."
NEW_Z1 = "2025년부터 재택근무는 주 3일까지 신청할 수 있다."
INDEX_2024 = {  # 이름 -> (내용, (3,) 벡터)
    "z1": (OLD_Z1, np.array([2, 1, 0])),
    "z2": ("연차 휴가는 1년에 15일이다.", np.array([0, 1, 2])),
    "z3": ("재택근무는 팀장 승인을 받아 신청한다.", np.array([2, 0, 0])),
}
INDEX_2025 = {**INDEX_2024, "z1": (NEW_Z1, INDEX_2024["z1"][1])}  # z1의 글만 바꾸고 벡터는 그대로
ANSWERS = ("주 2일", "주 3일")
# generator가 문서 하나를 붙여 받았을 때 두 답에 주는 확률(정한 값). 나머지 확률은 다른 답에 간다.
GENERATOR = {
    OLD_Z1: (0.90, 0.05),
    NEW_Z1: (0.05, 0.90),
    "재택근무는 팀장 승인을 받아 신청한다.": (0.30, 0.30),
    "연차 휴가는 1년에 15일이다.": (0.10, 0.10),
}
RAG_K = 2  # 글의 top-k. # 실제: facebook/rag-sequence-nq config의 n_docs는 5

# 논문 4.5절 "Index hot-swapping": 질문한 지도자 연도 -> {index 연도: 정답률 %}, 지도자 82명
INDEX_SWAP = {"2016": {"2016": 70, "2018": 12}, "2018": {"2016": 4, "2018": 68}}
WIKI_PASSAGES = 21_015_300  # wiki_dpr 문서 수(100단어 조각)
VECTOR_DIM = 768  # rag-sequence-nq config의 retrieval_vector_size
BART_LARGE_PARAMS = 406_000_000  # 논문 Appendix G의 BART-large parameter 수(2.3절은 400M으로 어림)
# 실제: Appendix G는 index를 728차원 15.3B 값으로 적지만 config와 BERT-base 출력은 768차원이다


@dataclass(frozen=True)
class RagResult:
    """top: 고른 문서 이름, p_z: (k,) 문서 확률, p_y: (2,) ANSWERS 순서의 최종 확률."""

    top: list[str]
    p_z: np.ndarray
    p_y: np.ndarray

    @property
    def answer(self) -> str:
        return ANSWERS[int(np.argmax(self.p_y))]


def rag_sequence(index: dict, k: int = RAG_K) -> RagResult:
    """p(y|x) = sum_{z in top-k} p(z|x) p(y|x,z). p(z|x)는 top-k 내적 점수의 softmax.

    예: rag_sequence(INDEX_2024).p_y -> [0.7386, 0.1172], 답 "주 2일"
    """
    names = list(index)
    scores = np.array([RAG_Q @ index[n][1] for n in names], dtype=float)  # 3, 1, 2
    order = stable_order(scores)[:k]
    p_z = np.exp(scores[order]) / np.exp(scores[order]).sum()
    gen = np.array([GENERATOR[index[names[i]][0]] for i in order])  # (k, 2)
    return RagResult([names[i] for i in order], p_z, p_z @ gen)


def index_values() -> dict[str, float]:
    """index에 든 값의 개수와 BART-large parameter 수의 비."""
    values = WIKI_PASSAGES * VECTOR_DIM
    return {"index_values": values, "ratio_to_bart": values / BART_LARGE_PARAMS}


# ---- chunking 글: 여섯 문장 규정 ------------------------------------------------------------
POLICY = (
    "재택근무 규정은 다음과 같다.",
    "재택근무는 주 2일까지 신청할 수 있다.",
    "단, 2025년부터 이 한도는 주 3일이다.",
    "재택근무 장비는 주 1회 점검한다.",
    "연차 휴가는 1년에 15일이다.",
    "휴가는 3일 전에 신청한다.",
)
QUESTION = "재택근무는 주 며칠까지 되나요?"
KEYWORDS = ("재택근무", "주", "며칠")  # 질문에서 뽑은 단어. 질문 벡터는 (1, 1, 1)
ANSWER_SENT = 2  # "단, 2025년부터 이 한도는 주 3일이다."의 번호(0부터)
TOY_K = 2
PROMPT_HEAD = "아래 문서만 보고 답하라."


def count(word: str, text: str) -> int:
    """공백으로 나눈 조각 가운데 word로 시작하는 것의 수. 조사를 떼지 않고 앞부분만 본다.

    예: count("재택근무", "재택근무는 주 2일까지") == 1, count("주", "주 1회") == 1
    """
    return sum(tok.strip(".,").startswith(word) for tok in text.split())


@dataclass(frozen=True)
class ToyRound:
    """한 번 자르고 고른 결과. counts는 chunk마다 KEYWORDS 횟수, scores는 그 합."""

    spec: ChunkSpec
    chunk_sents: list[tuple[int, ...]]
    counts: list[list[int]]
    scores: list[int]
    picked: list[int]
    pasted: Pasted

    @property
    def has_answer(self) -> bool:
        return ("policy", ANSWER_SENT) in self.pasted.sentences


def toy_round(spec: ChunkSpec, keywords: tuple[str, ...] = KEYWORDS, k: int = TOY_K) -> ToyRound:
    """규정을 spec대로 자르고, 단어 횟수의 합으로 점수를 매겨 top-k를 붙인다.

    예: toy_round(ChunkSpec(1)).scores == [1, 2, 1, 2, 0, 0], 붙는 글자 41자, 답 문장 빠짐
    """
    chunks = chunk_doc("policy", "", POLICY, spec)
    counts = [[count(w, c.text) for w in keywords] for c in chunks]
    scores = [sum(row) for row in counts]  # 질문 벡터 (1, ..., 1)과의 내적
    order = stable_order(np.array(scores, dtype=float))
    pasted = paste_top_k(chunks, order, k)
    picked = [int(i) for i in order[:k]]
    return ToyRound(spec, [c.sent_ids for c in chunks], counts, scores, picked, pasted)


def prompt(r: ToyRound) -> str:
    """글의 prompt 꼴: 지시, 고른 chunk(한 줄에 하나), 질문."""
    chunks = chunk_doc("policy", "", POLICY, r.spec)
    lines = [chunks[i].text for i in r.picked]
    return "\n".join([PROMPT_HEAD, "[문서]", *lines, "[질문]", QUESTION])
