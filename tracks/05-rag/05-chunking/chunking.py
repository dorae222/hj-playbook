"""문서를 문장 단위 chunk로 자르고, 고른 chunk에 답이 적힌 문장이 들어갔는지 센다.

실제 코드
- LangChain `TextSplitter`(chunk_size, chunk_overlap):
  https://github.com/langchain-ai/langchain/blob/master/libs/text-splitters/langchain_text_splitters/base.py
- LlamaIndex `SentenceSplitter`:
  https://github.com/run-llama/llama_index/blob/main/llama-index-core/llama_index/core/node_parser/text/sentence.py
- RAG 논문(Lewis et al., 2020)은 Wikipedia를 100단어씩 겹치지 않게 잘랐다: https://arxiv.org/abs/2005.11401

줄인 것
- 크기와 겹침을 문장 수로 센다. # 실제: LangChain은 글자 수(기본), LlamaIndex는 token 수로 센다.
- 문장 경계는 데이터가 나눠 둔 것을 쓴다. # 실제: 두 도구는 구분 문자나 문장 분리기로 직접 나눈다.
- prompt에 붙는 글은 chunk 글을 그대로 잇는다. 겹친 문장은 두 번 붙고, 글자 수도 두 번 센다.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

SentenceKey = tuple[str, int]  # (문서 id, 문서 안 문장 번호 0부터)


@dataclass(frozen=True)
class Chunk:
    """index에 넣는 조각 하나.

    sent_ids: 이 chunk에 든 문장 번호(문서 안, 0부터, 오름차순).
    title: 앞에 붙인 제목. 붙이지 않았으면 "".
    불변식: text == " ".join([title] + 문장들) (title이 ""이면 문장들만).
    """

    doc_id: str
    sent_ids: tuple[int, ...]
    title: str
    sentences: tuple[str, ...]

    @property
    def text(self) -> str:
        return " ".join(([self.title] if self.title else []) + list(self.sentences))


@dataclass(frozen=True)
class ChunkSpec:
    """자르는 방법. size가 None이면 문서 하나를 통째로 chunk 하나로 둔다(제목도 붙인다)."""

    size: int | None
    overlap: int = 0
    title: bool = False

    @property
    def name(self) -> str:
        """결과 표에 쓰는 이름. 예: sent2, sent2-overlap1, doc."""
        if self.size is None:
            return "doc"
        return f"sent{self.size}" + (f"-overlap{self.overlap}" if self.overlap else "")


def windows(n: int, size: int, overlap: int = 0) -> list[tuple[int, ...]]:
    """문장 n개를 size개씩, 이웃과 overlap개씩 겹치게 묶은 번호 목록.

    stride는 size - overlap이다. 앞 chunk가 이미 끝 문장까지 덮었으면 더 만들지 않는다.
    예: windows(6, 2) == [(0, 1), (2, 3), (4, 5)]
        windows(6, 2, 1) == [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]  # 글의 겹치기, chunk 5개
        windows(5, 2) == [(0, 1), (2, 3), (4,)]  # 마지막 chunk는 짧을 수 있다
    """
    if size < 1 or not 0 <= overlap < size:
        raise ValueError(f"size {size}, overlap {overlap}: 1 <= size, 0 <= overlap < size여야 한다")
    out = []
    for start in range(0, n, size - overlap):
        if start and start + overlap >= n:  # 새 문장 없이 앞 chunk의 꼬리만 남는 경우
            break
        out.append(tuple(range(start, min(start + size, n))))
    return out


def chunk_doc(doc_id: str, title: str, sentences: Sequence[str], spec: ChunkSpec) -> list[Chunk]:
    """문서 하나를 spec대로 자른다. 문장이 없는 문서는 빈 목록."""
    if spec.size is None:
        groups = [tuple(range(len(sentences)))] if sentences else []
        head = title
    else:
        groups = windows(len(sentences), spec.size, spec.overlap)
        head = title if spec.title else ""
    return [Chunk(doc_id, g, head, tuple(sentences[i] for i in g)) for g in groups]


@dataclass(frozen=True)
class Pasted:
    """prompt에 붙은 것. sentences는 붙은 (문서 id, 문장 번호), chars는 붙은 글자 수."""

    sentences: frozenset[SentenceKey]
    chars: int
    n_chunks: int


def paste_top_k(chunks: Sequence[Chunk], order: Iterable[int], k: int) -> Pasted:
    """순위 order의 앞 k개 chunk를 붙인다. 글자 수는 chunk 글 길이의 합(글의 41자, 83자 계산과 같다)."""
    picked = [chunks[i] for i in list(order)[:k]]
    keys = frozenset((c.doc_id, s) for c in picked for s in c.sent_ids)
    return Pasted(keys, sum(len(c.text) for c in picked), len(picked))


def paste_budget(chunks: Sequence[Chunk], order: Iterable[int], budget: int) -> Pasted:
    """순위대로 chunk를 붙이되 글자 수가 budget을 넘지 않게 한다.

    통째로 들어가지 않는 chunk를 만나면 그 chunk는 문장 단위로 앞에서부터 들어가는 데까지만 붙이고 멈춘다.
    chunk 사이의 구분 글자는 세지 않는다.
    """
    keys: set[SentenceKey] = set()
    used = n = 0
    for i in order:
        c = chunks[i]
        if used + len(c.text) <= budget:
            keys.update((c.doc_id, s) for s in c.sent_ids)
            used, n = used + len(c.text), n + 1
            continue
        part = len(c.title)  # 제목이 없으면 0
        for s, sent in zip(c.sent_ids, c.sentences, strict=True):
            add = len(sent) + (1 if part else 0)  # 앞 글과 잇는 공백 한 칸
            if used + part + add > budget:
                break
            keys.add((c.doc_id, s))
            part += add
        if part > len(c.title):  # 문장이 하나라도 들어갔을 때만 붙였다고 센다
            used, n = used + part, n + 1
        break
    return Pasted(frozenset(keys), used, n)


def evidence_hit(
    pasted: frozenset[SentenceKey], evidence: Mapping[str, Sequence[Sequence[int]]]
) -> bool:
    """근거 묶음 하나라도 문장이 모두 붙었으면 True. 묶음 하나가 claim을 판단하는 데 필요한 문장들이다."""
    return any(
        all((doc, s) in pasted for s in group)
        for doc, groups in evidence.items()
        for group in groups
    )


def evidence_recall(
    pasted: frozenset[SentenceKey], evidence: Mapping[str, Sequence[Sequence[int]]]
) -> float:
    """근거 문장(묶음을 모두 합친 것) 가운데 붙은 비율. 근거가 없으면 0."""
    need = {(doc, s) for doc, groups in evidence.items() for group in groups for s in group}
    return len(need & pasted) / len(need) if need else 0.0


def stable_order(scores: np.ndarray, depth: int | None = None) -> np.ndarray:
    """점수가 큰 순서의 번호. 점수가 같으면 앞 번호가 앞선다(글의 예제가 고르는 순서). shape (depth,).

    예: stable_order(np.array([1, 2, 1, 2, 0])) -> [1, 3, 0, 2, 4]
    """
    order = np.argsort(-scores, kind="stable")  # chunk 4만여 개라 전체를 정렬해도 질문당 몇 ms
    return order if depth is None else order[:depth]
