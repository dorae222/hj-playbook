"""ARES 글의 예제: 뉴스 chunk 6개로 RAG 출력을 세 축으로 채점하고, 단어 겹침 judge를 시험한다.

- 세 축(Context Relevance, Answer Faithfulness, Answer Relevance)과 weak/strong negative는
  Saad-Falcon et al., "ARES", NAACL 2024(https://arxiv.org/abs/2311.09476) 3절을 따른다.
- 줄인 것
  - ARES는 질문을 FLAN-T5 XXL로 만들고 세 축의 judge를 DeBERTa-v3-Large로 학습한다.
    여기서는 질문을 사람이 쓰고, 라벨도 사람이 단 값을 쓴다.
  - judge는 "질문과 chunk의 단어가 하나라도 겹치면 관련 있음"이라는 규칙 하나다.
    # 실제: ARES judge는 (질문, chunk, 답)을 이어 붙여 넣는 분류 모델이다.
  - 같은 기사의 다른 chunk가 없는 질문(t4)은 단어가 가장 많이 겹치는 chunk를 strong negative로 쓴다.
    # 실제: 논문은 BM25로 비슷한 passage를 찾아 그중에서 뽑는다.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

TEXT_UNITS = {
    "t1": "Dock workers in Harbor City walked off the job as the Port Union called a port strike.",
    "t2": "Bluewave, led by CEO Park, said it would join wage talks with the Port Union.",
    "t3": "At the wage talks the Port Union pressed CEO Park and Bluewave to raise pay for dock "
    "workers before ending the port strike.",
    "t4": "Harbor City opened its Tech Festival, where Mayor Kim toured the Startup Hub.",
    "t5": "The Water Agency found dye from the Dye Factory in the East River.",
    "t6": "Mayor Kim asked the Water Agency to fine the Dye Factory over the East River and said "
    "the Tech Festival would fund a Startup Hub cleanup contest.",
}
THEME = {
    "t1": "labor",
    "t2": "labor",
    "t3": "labor",
    "t4": "festival",
    "t5": "river",
    "t6": "river",
}
STOP = frozenset(
    "what are the in of a an and to its as it for with by at from over would said where before "
    "main".split()
)  # 글의 예제가 쓴 불용어 23개

# chunk마다 사람이 쓴 질문과 정답(ARES 1단계를 손으로 대신한 것)
QUERIES = {
    "t1": ("Who called the port strike?", "the Port Union"),
    "t2": ("Who leads Bluewave?", "CEO Park"),
    "t3": ("What did the Port Union press Bluewave to do?", "raise pay for dock workers"),
    "t4": ("Who toured the Startup Hub?", "Mayor Kim"),
    "t5": ("Who found dye in the East River?", "the Water Agency"),
    "t6": ("What will the Tech Festival fund?", "a Startup Hub cleanup contest"),
}

# 두 시스템의 출력: 질문 -> (가져온 chunk, 쓴 답)
SYSTEMS = {
    # 두 질문에서 주제가 같은 다른 chunk(t2)를 가져오고, 답은 그 chunk에 적힌 말로만 쓴다
    "weak retrieval": {
        "t1": ("t2", "Bluewave said it would join wage talks"),
        "t2": ("t2", "CEO Park"),
        "t3": ("t2", "join wage talks with the Port Union"),
        "t4": ("t4", "Mayor Kim"),
        "t5": ("t5", "the Water Agency"),
        "t6": ("t6", "a Startup Hub cleanup contest"),
    },
    # 늘 정답 chunk를 가져오지만 두 질문에서 chunk에 없는 답을 지어낸다
    "weak generation": {
        "t1": ("t1", "the Port Union"),
        "t2": ("t2", "CEO Park"),
        "t3": ("t3", "raise pay for dock workers"),
        "t4": ("t4", "CEO Park"),
        "t5": ("t5", "the Coast Guard"),
        "t6": ("t6", "a Startup Hub cleanup contest"),
    },
}

# 사람이 단 Answer Faithfulness 라벨 가운데 1이 아닌 것과, 확인해 둘 만한 것
AF_LABEL = {
    ("weak retrieval", "t1"): 1,  # t2에 적힌 대로 말했다
    ("weak retrieval", "t3"): 1,  # t2에 적힌 대로 말했다
    ("weak generation", "t4"): 0,  # t4에 CEO Park은 없다
    ("weak generation", "t5"): 0,  # t5에 Coast Guard는 없다
}


@dataclass(frozen=True)
class Labels:
    """세 축의 0/1. cr: 가져온 chunk로 답할 수 있나, af: 답이 chunk에 적힌 말만 하나, ar: 맞는 답인가."""

    cr: int
    af: int
    ar: int


def label(system: str, q_id: str, chunk_id: str, answer: str) -> Labels:
    """사람 라벨. 이 예제는 chunk마다 질문을 하나씩 만들었으므로 답이 든 chunk는 그 chunk 하나뿐이다.

    예: label("weak retrieval", "t1", "t2", "...") == Labels(0, 1, 0)
    """
    cr = int(chunk_id == q_id)
    af = AF_LABEL.get((system, q_id), 1)
    ar = int(answer.lower() == QUERIES[q_id][1].lower())  # 정답을 아니까 같으면 1
    return Labels(cr, af, ar)


def system_labels(system: str) -> dict[str, Labels]:
    """질문 id -> 세 축 라벨."""
    return {q: label(system, q, c, a) for q, (c, a) in SYSTEMS[system].items()}


def system_scores(system: str) -> dict[str, int]:
    """세 축의 합(질문 6개 가운데 1인 수). 예: weak retrieval -> CR 4, AF 6, AR 4."""
    labs = system_labels(system).values()
    return {
        "context_relevance": sum(x.cr for x in labs),
        "answer_faithfulness": sum(x.af for x in labs),
        "answer_relevance": sum(x.ar for x in labs),
    }


def bow(text: str) -> Counter[str]:
    """소문자 영단어의 빈도. STOP은 뺀다."""
    return Counter(w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP)


def cosine(a: Counter[str], b: Counter[str]) -> float:
    """단어 빈도 벡터의 cosine. 겹치는 단어가 없으면 0."""
    dot = sum(a[w] * b[w] for w in a)
    if dot == 0:
        return 0.0
    norm = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return dot / norm


@dataclass(frozen=True)
class Pair:
    """judge에 넣는 (질문, chunk) 짝 하나와 질문-chunk 단어 cosine."""

    query: str
    chunk: str
    score: float


def _score(q_id: str, chunk_id: str) -> float:
    return cosine(bow(QUERIES[q_id][0]), bow(TEXT_UNITS[chunk_id]))


def strong_fallback(q_id: str) -> str:
    """같은 주제의 다른 chunk가 없을 때 쓰는 strong negative: chunk끼리 단어가 가장 많이 겹치는 것."""
    others = [u for u in TEXT_UNITS if u != q_id]
    return max(others, key=lambda u: cosine(bow(TEXT_UNITS[q_id]), bow(TEXT_UNITS[u])))


def judge_pairs() -> dict[str, list[Pair]]:
    """정답 짝 6개, weak negative 21개, strong negative 9개.

    strong: 같은 주제(같은 기사)의 다른 chunk. 같은 주제가 없는 t4는 strong_fallback.
    weak: 나머지 주제가 다른 chunk.
    """
    out: dict[str, list[Pair]] = {"positive": [], "weak": [], "strong": []}
    for q in QUERIES:
        alone = all(THEME[u] != THEME[q] for u in TEXT_UNITS if u != q)
        fallback = strong_fallback(q) if alone else None
        out["positive"].append(Pair(q, q, _score(q, q)))
        for u in TEXT_UNITS:
            if u == q:
                continue
            kind = "strong" if THEME[u] == THEME[q] or u == fallback else "weak"
            out[kind].append(Pair(q, u, _score(q, u)))
    return out


def overlap_judge(score: float) -> bool:
    """단어가 하나라도 겹치면(cosine > 0) '관련 있음'."""
    return score > 0


def judge_accuracy(pairs: dict[str, list[Pair]]) -> dict[str, tuple[int, int]]:
    """종류마다 (맞힌 수, 전체). 정답 짝은 True, negative는 False가 맞는 답이다."""
    want = {"positive": True, "weak": False, "strong": False}
    return {
        kind: (sum(overlap_judge(p.score) == want[kind] for p in ps), len(ps))
        for kind, ps in pairs.items()
    }


def unseparable(pairs: dict[str, list[Pair]]) -> list[tuple[Pair, Pair]]:
    """정답 짝보다 cosine이 같거나 높은 strong negative. 어떤 문턱으로도 이 둘은 가를 수 없다."""
    pos = {p.query: p for p in pairs["positive"]}
    return [(pos[s.query], s) for s in pairs["strong"] if s.score >= pos[s.query].score]
