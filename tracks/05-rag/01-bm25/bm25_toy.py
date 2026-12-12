"""글 「BM25: 단어로 찾는 검색은 무엇을 셀까?」의 예제: 질문 "고양이 사료 추천"과 문서 다섯 개.

문서는 문장이 아니라 단어 빈도 표다(하이브리드 검색 글과 같은 예제). 빈도 표를 단어 나열로 풀어
BM25Index에 넣는다. 예: D1 = [고양이, 사료, 추천].
"""

from __future__ import annotations

from bm25 import BM25Index

VOCAB = ("고양이", "사료", "추천", "강아지", "간식", "건강")
# 문서마다 VOCAB 순서의 단어 빈도. 글의 표와 같다.
TF = {
    "D1": (1, 1, 1, 0, 0, 0),
    "D2": (3, 3, 0, 2, 2, 2),
    "D3": (0, 1, 1, 2, 0, 0),
    "D4": (1, 0, 0, 0, 1, 2),
    "D5": (0, 1, 0, 1, 1, 0),
}
DOC_NAMES = tuple(TF)
QUERY = ("고양이", "사료", "추천")
# 글 7절의 실제 규모: DPR 논문이 쓴 Wikipedia passage 수(Karpukhin et al., EMNLP 2020, Section 4.1).
WIKI_PASSAGES = 21_015_324
# 글이 idf를 보여 준 df 값들. 마지막은 passage의 절반.
WIKI_DFS = (1, 10, 1_000, 100_000, WIKI_PASSAGES // 2)


def toy_docs() -> list[list[str]]:
    """빈도 표를 단어 나열로 푼다. D2는 길이 12, D1은 3."""
    return [[w for w, n in zip(VOCAB, TF[d], strict=True) for _ in range(n)] for d in DOC_NAMES]


def toy_index(k1: float = 1.2, b: float = 0.75) -> BM25Index:
    """예제 문서 다섯 개의 index. avgdl = 26 / 5 = 5.2."""
    return BM25Index(toy_docs(), k1=k1, b=b)
