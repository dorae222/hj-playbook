"""GraphRAG 글의 예제: 가상의 도시 Lumen의 다리 문서 chunk 8개로 GraphRAG의 index를 만들고,
질문 하나에 읽는 양과 vector RAG가 가져오는 chunk를 비교한다.

- 방법은 Edge et al., "From Local to Global: A GraphRAG Approach to Query-Focused Summarization",
  arXiv:2404.16130 v2(https://arxiv.org/abs/2404.16130) 3절을 따른다.
  공개 코드: https://github.com/microsoft/graphrag
- community는 공개 코드가 부르는 것과 같은 함수 graspologic_native.hierarchical_leiden으로 나눈다.
  인자는 공개 코드의 기본값이다(max_cluster_size 10, seed 0xDEADBEEF).
- token은 논문이 쓴 gpt-4-turbo의 tokenizer(tiktoken cl100k_base)로 센다.
- 줄인 것
  - entity와 relationship은 손으로 적었다.
    # 실제: LLM이 chunk마다 entity, relationship과 그 설명을 뽑는다.
  - community 요약과 map 단계의 도움 점수(0~100)도 손으로 정했다.
    # 실제: LLM이 community의 entity·relationship 설명을 모아 보고서를 쓰고, 질문마다 점수를 낸다.
  - vector RAG의 embedding은 all-mpnet-base-v2이고 context window는 40 token이다.
    # 실제: 논문의 vector RAG(SS)와 모든 조건은 8k token context window를 쓴다(4.1.3절).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

CHUNKS = {
    "c1": "The Lumen Bridge was designed by Arno Vell and opened in 1931.",
    "c2": "The Halden Bridge, near the Lumen river, was designed by Mira Ost.",
    "c3": "Mira Ost trained in the studio of Arno Vell before she designed the Halden Bridge.",
    "c4": "The Lumen Bridge is lit every night by 400 lamps.",
    "c5": "Each autumn the Lantern Festival fills the Lumen Bridge with crowds who come to see "
    "the 400 lamps.",
    "c6": "The Lumen Tourism Office promotes the Lantern Festival in its city guide.",
    "c7": "The Lumen City Council closed the Halden Bridge in 2019 after inspectors found corroded "
    "steel cables.",
    "c8": "The City Council approved a repair budget for the Halden Bridge, and inspectors now check "
    "its cables every year.",
}  # c1, c2, c4는 Self-RAG 글의 문서 d2, d1, d3 그대로
RELATIONS = {
    "c1": [("Lumen Bridge", "Arno Vell")],
    "c2": [("Halden Bridge", "Mira Ost"), ("Halden Bridge", "Lumen River")],
    "c3": [("Mira Ost", "Arno Vell"), ("Halden Bridge", "Mira Ost")],
    "c4": [("Lumen Bridge", "Night Lamps")],
    "c5": [("Lantern Festival", "Lumen Bridge"), ("Lantern Festival", "Night Lamps")],
    "c6": [("Tourism Office", "Lantern Festival"), ("Tourism Office", "City Guide")],
    "c7": [
        ("City Council", "Halden Bridge"),
        ("Inspectors", "Steel Cables"),
        ("Steel Cables", "Halden Bridge"),
    ],
    "c8": [
        ("City Council", "Repair Budget"),
        ("Repair Budget", "Halden Bridge"),
        ("Inspectors", "Steel Cables"),
    ],
}  # chunk마다 LLM이 뽑았다고 치는 relationship (source, target)
THEMES = {
    "c1": "design",
    "c2": "design",
    "c3": "design",
    "c4": "lights and festival",
    "c5": "lights and festival",
    "c6": "lights and festival",
    "c7": "closure and repair",
    "c8": "closure and repair",
}  # 사람이 붙인 주제. 검색과 index는 쓰지 않고 결과를 읽을 때만 쓴다
SUMMARIES = {
    "A": "Mira Ost designed the Halden Bridge on the Lumen river. The City Council closed it in "
    "2019 and approved a repair budget.",
    "B": "Arno Vell designed the Lumen Bridge (1931). Its 400 lamps draw crowds to the autumn "
    "Lantern Festival, which the Tourism Office promotes.",
    "C": "Inspectors found corroded steel cables on the Halden Bridge and now check them every year.",
}
GLOBAL_Q = "What are the main themes in these bridge documents?"
LOCAL_Q = "Who designed the Lumen Bridge?"
HELPFULNESS = {
    GLOBAL_Q: {"A": 75, "B": 80, "C": 60},
    LOCAL_Q: {"A": 10, "B": 95, "C": 0},
}  # map 단계에서 LLM이 낸다고 치는 0~100점

LEIDEN = {
    "max_cluster_size": 10,
    "seed": 0xDEADBEEF,
    "resolution": 1.0,
    "randomness": 0.001,
    "use_modularity": True,
    "iterations": 1,
}  # microsoft/graphrag의 cluster_graph 기본값
WINDOW = 40  # 이 예제의 context window(token)
WIN, TIE, LOSE = 100, 50, 0  # win rate에서 한 번의 판정이 주는 점수(논문 Appendix G)

Edge = tuple[str, str]


def edge_weights(relations: Mapping[str, Sequence[Edge]] = RELATIONS) -> Counter[Edge]:
    """방향을 없앤 edge마다 나온 chunk 수. 예: (Halden Bridge, Mira Ost) -> 2(c2, c3)."""
    w: Counter[Edge] = Counter()
    for rels in relations.values():
        for a, b in rels:
            w[tuple(sorted((a, b)))] += 1  # type: ignore[index]
    return w


def community_groups(weights: Mapping[Edge, int], resolution: float = 1.0) -> list[list[str]]:
    """Leiden으로 나눈 level 0의 entity 묶음. 묶음 안과 묶음 순서 모두 이름순.

    resolution이 크면 더 잘게 나눈다. 예제 graph에서 0.25 -> 2개, 1.0 -> 3개, 2.0 -> 6개.
    """
    import graspologic_native as gn

    edges = [(a, b, float(c)) for (a, b), c in weights.items()]
    hcs = gn.hierarchical_leiden(
        edges=edges, starting_communities=None, **(LEIDEN | {"resolution": resolution})
    )
    level = min(
        h.level for h in hcs
    )  # 0. 10개(max_cluster_size)를 넘는 묶음이 없어 더 나누지 않는다
    members: dict[int, list[str]] = {}
    for h in hcs:
        if h.level == level:
            members.setdefault(h.cluster, []).append(h.node)
    return sorted(sorted(m) for m in members.values())


def leiden(weights: Mapping[Edge, int]) -> dict[str, str]:
    """entity -> community 이름(A, B, C). 기본 설정(resolution 1.0)으로 나눈다.

    이름은 읽기 쉽게 붙인다: Halden Bridge가 든 것 A, Lumen Bridge가 든 것 B, 나머지 C.
    """
    out = {}
    for group in community_groups(weights):
        name = "A" if "Halden Bridge" in group else "B" if "Lumen Bridge" in group else "C"
        out |= dict.fromkeys(group, name)
    return out


def modularity(weights: Mapping[Edge, int], part: Mapping[str, str]) -> float:
    """나눈 결과의 modularity(resolution 1). community 안 edge가 우연보다 얼마나 많은가."""
    import graspologic_native as gn

    ids = {c: i for i, c in enumerate(sorted(set(part.values())))}
    edges = [(a, b, float(c)) for (a, b), c in weights.items()]
    return gn.modularity(
        edges=edges, communities={n: ids[c] for n, c in part.items()}, resolution=1.0
    )


def chunk_cover(part: Mapping[str, str]) -> dict[str, str]:
    """chunk마다 그 relationship이 정보를 주는 community. 예: c3 -> AB."""
    return {
        cid: "".join(sorted({part[x] for rel in rels for x in rel}))
        for cid, rels in RELATIONS.items()
    }


def count_tokens(texts: Mapping[str, str]) -> dict[str, int]:
    """글마다 cl100k_base token 수. 예: CHUNKS 합 152, SUMMARIES 합 81."""
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    return {k: len(enc.encode(v)) for k, v in texts.items()}


def map_reduce_order(helpfulness: Mapping[str, int]) -> list[str]:
    """0점을 버리고 점수가 높은 순서로 reduce에 넣는다. 예: A 75, B 80, C 60 -> [B, A, C]."""
    kept = [(score, c) for c, score in helpfulness.items() if score > 0]
    return [c for _, c in sorted(kept, reverse=True)]


def win_rate(wins: int, ties: int, losses: int) -> float:
    """판정마다 이기면 100, 비기면 50, 지면 0을 주고 평균한다. 예: 6, 2, 2 -> 70."""
    total = wins + ties + losses
    return (WIN * wins + TIE * ties + LOSE * losses) / total


@dataclass(frozen=True)
class Window:
    """context window에 넣은 chunk와 token, 담긴 주제."""

    chunks: tuple[str, ...]
    tokens: int
    themes: tuple[str, ...]


def fill_window(order: Sequence[str], tokens: Mapping[str, int], window: int = WINDOW) -> Window:
    """유사도 순서대로 chunk를 넣다가 다음 chunk가 window를 넘으면 멈춘다(논문의 SS 설명)."""
    picked, used = [], 0
    for c in order:
        if used + tokens[c] > window:
            break
        picked.append(c)
        used += tokens[c]
    return Window(tuple(picked), used, tuple(sorted({THEMES[c] for c in picked})))


def mpnet_similarities(queries: Sequence[str]) -> dict[str, dict[str, float]]:
    """질문마다 chunk의 cosine(all-mpnet-base-v2, 정규화한 벡터의 내적). 처음이면 모델(약 420MB)을 받는다."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cpu")
    ids = list(CHUNKS)
    e = model.encode([CHUNKS[i] for i in ids], normalize_embeddings=True)  # (8, 768)
    qe = model.encode(list(queries), normalize_embeddings=True)  # (질문 수, 768)
    return {
        q: dict(zip(ids, (e @ v).tolist(), strict=True)) for q, v in zip(queries, qe, strict=True)
    }


def similarity_order(sims: Mapping[str, float]) -> list[str]:
    """cosine이 높은 순서. 같으면 chunk 번호 순서."""
    return sorted(sims, key=lambda c: (-round(sims[c], 6), c))
