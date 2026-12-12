"""RAPTOR 글의 예제: 신데렐라 이야기를 chunk 6개로 자르고 요약 노드를 쌓아, 같은 token 예산에서
chunk만 검색, collapsed tree, tree traversal이 무엇을 가져오는지 센다.

- 방법은 Sarthi et al., "RAPTOR", ICLR 2024(https://arxiv.org/abs/2401.18059) 3절을 따른다.
  공개 코드: https://github.com/parthsarthi03/raptor
- 줄인 것
  - 벡터는 손으로 정한 3차원 값이다. 축은 차례로 (계모와 집, 요정과 마법, 왕자와 구두).
    # 실제: chunk와 요약을 SBERT(multi-qa-mpnet-base-cos-v1)로 embed한다.
  - 요약 노드의 벡터는 자식 벡터 평균의 방향이다. 요약 글은 손으로 썼다.
    # 실제: GPT-3.5-turbo가 cluster의 글을 요약하고, 그 요약 글을 다시 embed한다.
  - cluster 수를 3으로 정하고 GMM 하나로 묶는다.
    # 실제: UMAP으로 차원을 줄인 뒤 BIC로 cluster 수를 고르고, 확률이 문턱을 넘으면 여러 cluster에 넣는다.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from sklearn.mixture import GaussianMixture

LEAF_TOKENS = 100  # chunk 하나의 token 수(이 예제가 정한 값)
SUMMARY_TOKENS = 130  # 요약 하나의 token 수. 논문 Appendix C의 요약 평균 131 token에 맞춤
BUDGET = 300  # 이 예제의 token 예산. 논문의 주요 실험은 2,000
N_CLUSTERS = 3
GMM_SEED = 0
GMM_REG_COVAR = 1e-3  # 점 6개로 분산을 추정하므로 sklearn 기본(1e-6)보다 크게 둔다

EVENTS = {
    "E1": "chores",
    "E2": "invitation",
    "E3": "fairy magic",
    "E4": "lost slipper",
    "E5": "search for owner",
    "E6": "wedding",
}

# 이름 -> (내용, 벡터, 담긴 사건)
CHUNKS: dict[str, tuple[str, tuple[int, int, int], str]] = {
    "c1": ("신데렐라는 계모와 두 언니 밑에서 재투성이로 일한다", (3, 0, 0), "E1"),
    "c2": ("왕궁 무도회 초대장이 오지만 계모는 신데렐라를 집에 남긴다", (2, 0, 1), "E2"),
    "c3": (
        "요정 대모가 호박을 마차로, 누더기를 드레스로 바꾼다. 마법은 자정에 풀린다",
        (0, 3, 0),
        "E3",
    ),
    "c4": (
        "무도회에서 왕자와 춤추다 자정에 달아나며 유리 구두 한 짝을 떨어뜨린다",
        (0, 2, 2),
        "E4",
    ),
    "c5": ("왕자는 구두가 맞는 사람을 찾아 집집마다 다닌다", (1, 0, 3), "E5"),
    "c6": ("구두가 신데렐라의 발에 맞고, 신데렐라는 왕자와 결혼한다", (0, 0, 3), "E6"),
}
SUMMARY_TEXT = {
    "s1": "계모 집에서 일하던 신데렐라는 무도회 초대장이 왔는데도 집에 남겨진다",
    "s2": "요정의 마법으로 무도회에 간 신데렐라는 자정에 달아나며 구두를 떨어뜨린다",
    "s3": "왕자는 구두 주인을 찾아다니고, 구두가 맞은 신데렐라와 결혼한다",
    "r": "계모 집에서 일하며 무도회에도 못 가던 신데렐라가 요정의 마법으로 무도회에 가고, "
    "자정에 떨어뜨린 구두를 들고 찾아온 왕자와 결혼한다",
}
QUERIES = {
    "detail": ("마법은 몇 시에 풀릴까?", (1, 3, 0)),
    "theme": ("신데렐라는 어떻게 행복한 결말에 이르렀을까?", (1, 1, 1)),
}


def unit(v: Sequence[float]) -> np.ndarray:
    """길이 1로 만든 벡터 (d,)."""
    a = np.asarray(v, dtype=float)
    return a / np.linalg.norm(a)


@dataclass
class Node:
    """tree의 노드. layer 0은 chunk, 1 이상은 요약. events는 이 노드의 글에 담긴 사건."""

    name: str
    text: str
    vec: np.ndarray  # (3,), 길이 1
    layer: int
    tokens: int
    events: frozenset[str]
    kids: list[str] = field(default_factory=list)


def leaves() -> dict[str, Node]:
    """layer 0 노드 6개."""
    return {
        n: Node(n, text, unit(v), 0, LEAF_TOKENS, frozenset({ev}))
        for n, (text, v, ev) in CHUNKS.items()
    }


def cluster(nodes: Sequence[Node], k: int = N_CLUSTERS) -> list[list[str]]:
    """GMM(spherical)으로 묶고, 묶음을 첫 노드의 순서로 정렬한다. 예: [[c1, c2], [c3, c4], [c5, c6]]."""
    x = np.stack([n.vec for n in nodes])  # (노드 수, 3)
    gmm = GaussianMixture(
        k, covariance_type="spherical", random_state=GMM_SEED, reg_covar=GMM_REG_COVAR
    )
    labels = gmm.fit(x).predict(x)
    groups: dict[int, list[str]] = {}
    for node, lab in zip(nodes, labels, strict=True):
        groups.setdefault(int(lab), []).append(node.name)
    return sorted(groups.values(), key=lambda g: [n.name for n in nodes].index(g[0]))


def parent(name: str, kids: Sequence[Node], layer: int) -> Node:
    """자식을 요약한 노드. 벡터는 자식 벡터 평균의 방향, 사건은 자식 사건의 합집합."""
    vec = unit(np.mean([k.vec for k in kids], axis=0))
    events = frozenset().union(*(k.events for k in kids))
    return Node(
        name, SUMMARY_TEXT[name], vec, layer, SUMMARY_TOKENS, events, [k.name for k in kids]
    )


def build_tree() -> dict[str, Node]:
    """chunk 6 + 요약 3(layer 1) + 이야기 전체 요약 1(layer 2) = 노드 10개."""
    nodes = leaves()
    summaries = []
    for name, group in zip(("s1", "s2", "s3"), cluster(list(nodes.values())), strict=True):
        summaries.append(parent(name, [nodes[g] for g in group], layer=1))
    nodes |= {s.name: s for s in summaries}
    nodes["r"] = parent("r", summaries, layer=2)
    return nodes


@dataclass(frozen=True)
class Retrieved:
    """검색 결과. nodes는 고른 순서, tokens는 쓴 예산, events는 담긴 사건."""

    nodes: tuple[str, ...]
    tokens: int
    events: frozenset[str]


def _result(tree: dict[str, Node], picked: Sequence[str]) -> Retrieved:
    events = frozenset().union(*(tree[n].events for n in picked)) if picked else frozenset()
    return Retrieved(tuple(picked), sum(tree[n].tokens for n in picked), events)


def scores(tree: dict[str, Node], q: Sequence[float]) -> dict[str, float]:
    """노드마다 질문과의 cosine."""
    qv = unit(q)
    return {n: float(node.vec @ qv) for n, node in tree.items()}


def fill(
    tree: dict[str, Node], candidates: Sequence[str], q: Sequence[float], budget: int
) -> Retrieved:
    """cosine이 높은 순서로 예산 안에 들어가는 노드를 담는다. 넘는 노드는 건너뛰고 다음을 본다."""
    s = scores(tree, q)
    picked, used = [], 0
    for n in sorted(candidates, key=lambda n: -s[n]):  # 같은 점수면 candidates 순서(stable sort)
        if used + tree[n].tokens <= budget:
            picked.append(n)
            used += tree[n].tokens
    return _result(tree, picked)


def flat(tree: dict[str, Node], q: Sequence[float], budget: int = BUDGET) -> Retrieved:
    """chunk(layer 0)만 놓고 검색한다."""
    return fill(tree, [n for n, node in tree.items() if node.layer == 0], q, budget)


def collapsed(tree: dict[str, Node], q: Sequence[float], budget: int = BUDGET) -> Retrieved:
    """tree를 한 줄로 눕혀 노드 10개를 함께 검색한다. 예: theme 질문 -> r, c4 (230 token, 사건 6)."""
    return fill(tree, list(tree), q, budget)


def traversal(tree: dict[str, Node], q: Sequence[float]) -> Retrieved:
    """맨 위에서 시작해 자식 가운데 가장 가까운 것 하나(k = 1)를 골라 layer 0까지 내려간다."""
    s = scores(tree, q)
    top = max(node.layer for node in tree.values())
    path = [max((n for n, node in tree.items() if node.layer == top), key=lambda n: s[n])]
    while tree[path[-1]].kids:
        path.append(max(tree[path[-1]].kids, key=lambda n: s[n]))
    return _result(tree, path)


def method_rows(tree: dict[str, Node] | None = None) -> list[dict]:
    """질문 x 방법마다 고른 노드, token, 사건 수. results/raptor_toy.csv의 행."""
    tree = tree or build_tree()
    rows = []
    for key, (_, q) in QUERIES.items():
        for method, r in (
            ("chunks only", flat(tree, q)),
            ("collapsed tree", collapsed(tree, q)),
            ("tree traversal", traversal(tree, q)),
        ):
            rows.append(
                {"query": key, "method": method, "nodes": " ".join(r.nodes)}
                | {"tokens": r.tokens, "events": len(r.events)}
            )
    return rows
