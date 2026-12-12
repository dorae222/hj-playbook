"""BM25: 질문 단어가 문서에 몇 번, 얼마나 드물게, 얼마나 짧은 문서에 나왔는지로 점수를 낸다.

식
- 점수(q, D) = sum_{w in q} idf(w) * f(w, D) * (k1 + 1) / (f(w, D) + k1 * (1 - b + b * |D| / avgdl))
  Robertson & Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond", 2009, Eq. 3.15에
  흔한 변형인 (k1 + 1)을 분자에 곱한 꼴. https://doi.org/10.1561/1500000019
- idf(w) = ln(1 + (N - df + 0.5) / (df + 0.5)): Lucene BM25Similarity의 식. 원래 식(RSJ)은 1을 더하지
  않아 절반 넘는 문서에 나온 단어의 idf가 음수가 된다.
  https://github.com/apache/lucene/blob/releases/lucene/10.3.2/lucene/core/src/java/org/apache/lucene/search/similarities/BM25Similarity.java
- k1 = 1.2, b = 0.75: Lucene의 기본값.

줄인 것
- 질문에 같은 단어가 두 번 나와도 한 번으로 센다(질문 쪽 빈도 항을 두지 않는다).
- 단어 나누기는 소문자로 바꾼 뒤 영문자·숫자 덩어리로 자르는 것뿐이다. stemming, 불용어 제거가 없다.
  # 실제: Elasticsearch의 english analyzer는 stemming과 불용어 제거를 한다(BEIR의 BM25 기준값).
- Lucene은 문서 길이를 1 byte로 줄여 저장한다(SmallFloat). 여기서는 길이를 정확히 쓴다.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

K1 = 1.2  # 빈도가 커질 때 점수가 얼마나 빨리 포화되는가. 상한은 k1 + 1.
B = 0.75  # 길이 보정의 세기. 0이면 길이를 보지 않고, 1이면 길이 비율을 그대로 쓴다.
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """소문자로 바꾼 뒤 영문자·숫자 덩어리를 단어로 본다. 예: "IL-6 levels" -> ["il", "6", "levels"]."""
    return _TOKEN.findall(text.lower())


def idf_lucene(df: int, n_docs: int) -> float:
    """ln(1 + (N - df + 0.5) / (df + 0.5)). 언제나 0보다 크다.

    예: N = 5, df = 3 -> 0.539. N = 21,015,324, df = 10 -> 14.51
    """
    return math.log(1 + (n_docs - df + 0.5) / (df + 0.5))


def idf_rsj(df: int, n_docs: int) -> float:
    """원래 식 ln((N - df + 0.5) / (df + 0.5)). df가 N의 절반을 넘으면 음수가 된다."""
    return math.log((n_docs - df + 0.5) / (df + 0.5))


def length_norm(doc_len: float, avgdl: float, b: float = B) -> float:
    """길이 보정 괄호 1 - b + b * |D| / avgdl. 평균 길이 문서에서 1, 긴 문서일수록 크다."""
    return 1 - b + b * doc_len / avgdl


def tf_part(f: float, doc_len: float, avgdl: float, k1: float = K1, b: float = B) -> float:
    """빈도 부분 f * (k1 + 1) / (f + k1 * 길이 보정). f가 커지면 k1 + 1에 다가간다.

    예: 평균 길이 문서, k1 = 1.2에서 f = 1 -> 1.00, f = 3 -> 1.57, f = 100 -> 2.17
    """
    return f * (k1 + 1) / (f + k1 * length_norm(doc_len, avgdl, b))


@dataclass
class BM25Index:
    """inverted index: 단어 -> (그 단어가 나온 문서 번호, 그 문서에서의 빈도).

    docs에는 단어 목록을 넣는다. 문서 번호는 docs의 순서(0부터)다.
    불변식: postings의 문서 번호 배열과 빈도 배열은 길이가 같고, 빈도는 1 이상이다.
    """

    docs: Sequence[Sequence[str]]
    k1: float = K1
    b: float = B
    postings: dict[str, tuple[np.ndarray, np.ndarray]] = field(init=False)
    doc_len: np.ndarray = field(init=False)  # (N,) 단어 수
    avgdl: float = field(init=False)

    def __post_init__(self) -> None:
        lists: dict[str, tuple[list[int], list[int]]] = {}
        for i, words in enumerate(self.docs):
            for w, f in Counter(words).items():
                ids, tfs = lists.setdefault(w, ([], []))
                ids.append(i)
                tfs.append(f)
        self.postings = {w: (np.array(a), np.array(t, float)) for w, (a, t) in lists.items()}
        self.doc_len = np.array([len(d) for d in self.docs], float)
        self.avgdl = float(self.doc_len.mean())

    @property
    def n_docs(self) -> int:
        return len(self.docs)

    def df(self, word: str) -> int:
        """word가 나온 문서 수. 없는 단어는 0."""
        return len(self.postings[word][0]) if word in self.postings else 0

    def idf(self, word: str) -> float:
        return idf_lucene(self.df(word), self.n_docs)

    def term_scores(self, word: str) -> np.ndarray:
        """단어 하나가 문서마다 준 점수 idf * 빈도 부분. shape (N,), 단어가 없는 문서는 0."""
        out = np.zeros(self.n_docs)
        if word not in self.postings:
            return out
        ids, tfs = self.postings[word]
        norm = 1 - self.b + self.b * self.doc_len[ids] / self.avgdl
        out[ids] = self.idf(word) * tfs * (self.k1 + 1) / (tfs + self.k1 * norm)
        return out

    def scores(self, query: Sequence[str]) -> np.ndarray:
        """질문 단어 목록의 BM25 점수. 같은 단어는 한 번만 센다. shape (N,)."""
        total = np.zeros(self.n_docs)
        for w in dict.fromkeys(query):  # 순서를 지키며 중복을 뺀다
            total += self.term_scores(w)
        return total


def tfidf_scores(index: BM25Index, query: Sequence[str]) -> np.ndarray:
    """비교용 TF-IDF: sum f(w, D) * ln(N / df). 빈도를 포화시키지 않고 길이를 보지 않는다."""
    total = np.zeros(index.n_docs)
    for w in dict.fromkeys(query):
        if w in index.postings:
            ids, tfs = index.postings[w]
            total[ids] += tfs * math.log(index.n_docs / len(ids))
    return total


def rank_of(scores: Sequence[float], names: Sequence[str]) -> dict[str, int]:
    """점수가 큰 순서의 순위(1부터). 점수가 같으면 앞에 적힌 이름이 앞선다."""
    order = sorted(range(len(names)), key=lambda i: -scores[i])
    return {names[i]: r for r, i in enumerate(order, start=1)}
