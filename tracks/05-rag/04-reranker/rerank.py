"""reranker의 점수와, 상위 후보 n개만 다시 매기는 두 단계 검색.

embedding은 질문과 문서를 따로 벡터로 만든 뒤 cosine으로 비교한다. reranker는 질문과 문서를 한 입력으로
읽고 "이 문서가 질문의 요구를 만족하는가"에 yes라고 답할 확률을 점수로 쓴다.

실제 코드와 논문
- Qwen3-Reranker 모델 카드의 점수 코드: 마지막 위치 logit에서 "no", "yes" 두 개만 꺼내
  log_softmax 뒤 yes 쪽을 exp. https://huggingface.co/Qwen/Qwen3-Reranker-0.6B
- Qwen3-VL-Reranker는 같은 값을 sigmoid(logit(yes) - logit(no))로 적는다(논문 식 5).
  https://arxiv.org/abs/2601.04720
- 두 단계 검색과 MTEB-R 표: Zhang et al., "Qwen3 Embedding", 2025. https://arxiv.org/abs/2506.05176

줄인 것
- 점수는 문서마다 따로 낸다(pointwise). 후보 여럿을 한 번에 보고 순서를 내는 listwise reranker는 다루지 않는다.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

SHORTLIST = 100  # embedding이 reranker에 넘기는 후보 수. Qwen3 Embedding 보고서 Table 4와 같은 값


def yes_probability(logit_yes: float, logit_no: float) -> float:
    """두 logit만으로 softmax를 계산한 yes 쪽 확률. 0~1, 두 logit의 차이에만 달려 있다.

    >>> round(yes_probability(3.0, -1.0), 3)
    0.982
    """
    # log_softmax([no, yes])[1]을 exp한 값과 sigmoid(yes - no)는 같은 식이다.
    return 1.0 / (1.0 + math.exp(logit_no - logit_yes))


def model_calls(n_docs: int, shortlist: int = SHORTLIST) -> dict[str, int]:
    """질문 하나가 들어왔을 때 모델에 넣는 횟수. 문서 벡터는 미리 만들어 두었다고 본다.

    반환 키: "embedding"(질문 1번), "reranker"(문서마다 1번), "two-stage"(질문 1번 + 후보 수).

    >>> model_calls(1_000_000)["two-stage"]
    101
    """
    return {"embedding": 1, "reranker": n_docs, "two-stage": 1 + min(n_docs, shortlist)}


def rerank_top(ranked: Sequence[str], score: Callable[[str], float], n: int) -> list[str]:
    """앞 n개만 score가 큰 순서로 다시 놓고, n번째 뒤는 그대로 둔다. 길이와 문서 집합은 바뀌지 않는다.

    같은 점수면 원래 순서를 지킨다(sorted는 stable).

    >>> rerank_top(["a", "b", "c"], {"a": 0.1, "b": 0.9, "c": 1.0}.get, 2)
    ['b', 'a', 'c']
    """
    head = sorted(ranked[:n], key=score, reverse=True)
    return head + list(ranked[n:])


def rerank_run(
    run: Mapping[str, Sequence[str]], scores: Mapping[str, Mapping[str, float]], n: int
) -> dict[str, list[str]]:
    """질문마다 rerank_top. scores는 {질문 id: {문서 id: reranker 점수}}로 앞 n개를 모두 담아야 한다."""
    return {qid: rerank_top(ranked, scores[qid].__getitem__, n) for qid, ranked in run.items()}
